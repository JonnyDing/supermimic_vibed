# SuperMimic reproduction on Isaac Lab 3 (kit-less, MuJoCo-Warp)

**Unofficial** reproduction of *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World
Model* (arXiv 2610.28480) — no official code is released, so everything here is implemented from
the paper. Target experiment: whole-body motion tracking on the **RoboParty RP1** (28 DoF) over a
locally retargeted LAFAN1 library — 77 clips, 496,595 frames (4.60 h at 30 fps), one GPU.
For scale, the paper's controlled comparison (Fig. 4a), one tracker for 40 clips, reaches evaluation
normalized return 0.82 after 1.2 h on an H100.

Author: **Chong Zhang** (ETH Zurich). License: [MIT](LICENSE).

> **Lineage:** this working copy continues [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
> (rebased onto `2a26b2f`) with RoboParty RP1 as the primary robot: LAFAN1->RP1 retargeting
> (`tools/retarget_rp1.py`), per-robot profiles (`supermimic/robot_registry.py`), live evaluation
> playback, standalone-Newton sim2sim and deployment tooling.

> **Disclaimer:** this repository was speed-vibecoded in 1 hour with an AI coding
> assistant. It
> deliberately does not live under any lab's organization, because the code is too much "slop"
> for that: fast and unreviewed. Use it at
> your own risk.

> **One RP1 tracker for all 77 retargeted LAFAN1 clips** — a single deterministic policy and one
> shared differentiable world model cover walking, running, jumps, dance and fall-and-get-up; every
> clip added to `data/lafan1_rp1/` trains the same tracker, which is the paper's point.

Progress and timestamps: [MILESTONES.md](MILESTONES.md).

## Layout

| Path | What |
|---|---|
| `IsaacLab/` | Isaac Lab `main` @ 46d6cc3 (VERSION 3.0.0), unmodified — cloned by `tools/setup.sh`, not tracked |
| `docker/` | `Dockerfile`: `supermimic:latest` = `isaac-lab-kitless:main-46d6cc3` (built from `IsaacLab/docker/Dockerfile.kitless`) + tmux, ffmpeg, gcc (for `torch.compile`); `run_container.sh` |
| `data/` | not tracked; the per-robot working copies: `lafan1_rp1/` (retargeted 30 fps CSVs — the training library), `lafan1_bvh/` (original LAFAN1 BVHs), `rp1_description/` (downloaded model), `rp1_usd/` (generated USD), `ground/` (Isaac ground-plane cache) |
| `assets/` | the robot model descriptions that ship with the code: `assets/rp1/` with the MJCF, URDF, calibration, constants and license, plus a `meshes` symlink into `data/` (`tools/sync_robot_assets.py --robot rp1`); the profile reads here first |
| `supermimic/` | implementation (see below) |
| `tools/` | setup, asset conversion and syncing, ground-plane cache, tests, benchmark, retargeting, plotting, rendering, failure analysis |
| `checkpoints/` | a single legacy reference checkpoint from the first reproduction of the paper comparison (policy + world model); the RP1 flow trains its own |
| `deploy/` | ONNX export and hardware bring-up (`deploy/README.md`); exported artifacts go to the untracked `deploy/assets/` |
| `logs/<run>/` | not tracked: `train_log.csv`, `eval.csv`, checkpoints, stdout |
| `results/` | figures and GIFs from the earlier reference run; full videos are rendered locally with `tools/render.py` |

## Setup

Neither Isaac Lab nor any data is included in this repository; the steps below fetch them.

**Requirements:** Linux, an NVIDIA GPU (trained on: RTX 4090; the upstream image was tested on an
RTX PRO 6000 Blackwell, driver 580 / CUDA 13), ~0.5 GB for the RP1 data and assets, and either
Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work, ~20 GB of images) **or** a
host Python environment with Isaac Lab 3 kit-less installed (on this machine: conda env
`supermimic`). The RP1 commands below are written without the container prefix; inside the image
they are identical with `docker exec supermimic` in front.

Physics: Newton with the MuJoCo-Warp solver (`NewtonCfg(MJWarpSolverCfg(...))`), no Kit, no PhysX;
50 Hz control, 4 substeps of 5 ms, implicitfast integrator, MuJoCo collision pipeline.

### 1. Isaac Lab (kit-less Docker image, optional)

The code runs against Isaac Lab 3 `main` at commit
[`46d6cc3`](https://github.com/isaac-sim/IsaacLab/commit/46d6cc3d7b115906fad12efd372fbf69f4e3d3ed)
(VERSION 3.0.0), unmodified, inside Isaac Lab's **kit-less** image (no Isaac Sim / Kit, no PhysX).
Newer `main` commits may work but are untested.

```bash
tools/setup.sh
```

which is equivalent to:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout 46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
(cd IsaacLab && docker build -f docker/Dockerfile.kitless -t isaac-lab-kitless:main-46d6cc3 .)
docker build -t supermimic:latest docker/     # + tmux, ffmpeg, gcc
```

Then start the long-lived container (repository mounted at `/workspace/supermimic`; set
`SUPERMIMIC_WORKSPACE` to mount it elsewhere — `run_train.sh` and the download scripts read the same
variable):

```bash
docker/run_container.sh 0 128g     # GPU index 0, 128 GB memory cap
```

### 2. Data: the RP1 model and the retargeted LAFAN1 library

| What | Source | License | Goes to |
|---|---|---|---|
| RP1 training model: `rp1_28dof.xml` (MJCF, capsule collision), `rp1.urdf`, `robot.yaml`, calibration, actuator constants | GitHub `Roboparty/PartyMimic` @ `7692a72` | RoboParty (vendored with the files) | `data/rp1_description/`, then vendored to `assets/rp1/` |
| RP1 meshes (31 STLs, ~80 MB) | GitHub `Roboparty/rp1_description` @ `19081d6` | RoboParty | `data/rp1_description/meshes/` |
| LAFAN1 30 Hz BVH mocap clips (77 selected) | official Ubisoft La Forge *First Person Lafan1 Library* release (placed by hand) | CC BY-NC-ND 4.0 | `data/lafan1_bvh/*.bvh` |
| Retargeting building blocks: BVH reader and the LAFAN1->small-humanoid IK mapping template | GitHub [`YanjieZe/GMR`](https://github.com/YanjieZe/GMR), checked out as `../GMR` | MIT | read at run time only; **GMR's own dependencies are not needed** |

```bash
tools/download_rp1.sh                          # model description + meshes, vendored into assets/rp1/
git clone https://github.com/YanjieZe/GMR.git ../GMR
mkdir -p data/lafan1_bvh                       # copy the original 30 Hz LAFAN1 BVHs here
GMR_DIR=../GMR OPENBLAS_NUM_THREADS=1 python tools/retarget_rp1.py --workers 8
python tools/mjcf_to_usd.py --robot rp1        # offline USD conversion for Isaac Lab spawning
python tools/download_ground.sh                # caches the ground plane once (avoids an S3 stall)
python tools/test_env.py --robot rp1           # torch FK vs simulator, should agree to ~1e-6
```

The retargeter defaults to the BVHs in `data/lafan1_bvh/` and writes CSVs into the RP1 motion
library the profile trains on (`data/lafan1_rp1/`); `--source`/`--dest` override both. Without
`GMR_DIR` it looks for a GMR checkout beside this repository and exits with advice if that is not
one. The USD conversion must run offline because the kit-less importers cannot run inside an Isaac
Lab process (see Deviations). Expected result:

```
data/
├── lafan1_bvh/                 77 source BVHs (30 fps)
├── lafan1_rp1/                 77 retargeted CSVs — 496,595 frames (4.60 h), 35 columns:
│                               base xyz, base quat xyzw, 28 joint angles (MJCF tree order)
├── rp1_description/
│   ├── rp1.urdf  rp1_28dof.xml  robot.yaml  calibration  constants
│   └── meshes/*.STL              31 meshes
└── rp1_usd/rp1_28dof/            generated USD (+ payloads/)
```

`tools/download_rp1.sh` ends by vendoring the model description into the project: `assets/rp1/`
holds the MJCF, URDF, robot yaml, calibration, constants and license, and its `meshes` entry is a
*symlink* to the STL folder in `data/` (meshes stay out of git). `supermimic/rp1.py` and the RP1
tools read `assets/rp1/` first and fall back to `data/rp1_description/`, so a checkout carries its
robot model. `tools/sync_robot_assets.py --robot rp1` repairs it, `--check` only reports drift.

## Usage

Every entry point takes `--robot` (the names come from `supermimic/robot_registry.py`), and each
robot has its own checkpoints, motion library (`data/lafan1_<robot>/`) and assets
(`data/<robot>_description/`, `data/<robot>_usd/`). Passing a checkpoint trained on another robot
fails with that advice instead of a tensor-shape error.

```bash
python supermimic/train.py --robot rp1 --log_dir logs/rp1_lafan1_v2      # long runs: tmux
python supermimic/evaluate.py --robot rp1 --run_dir logs/rp1_lafan1_v2 --watch           # scores every new checkpoint on all 77 clips -> eval.csv
python supermimic/evaluate.py --robot rp1 --ckpt logs/rp1_lafan1_v2/ckpt_XXXXXX.pt --motion walk1_subject1 --visualizer newton_gl   # live playback in the Newton viewer
python tools/plot.py logs/rp1_lafan1_v2 --out results/rp1_curve.png      # robot/clip count from logs/<run>/args.json
python supermimic/evaluate.py --robot rp1 --ckpt "$CK" --record traj.npz               # all 77 clips, JSON metrics + recorded rollout
python tools/render.py traj.npz out.mp4 --clips walk1_subject1 --seconds 10             # robot comes from the npz
python tools/sim2sim_newton.py --robot rp1 --ckpt "$CK" --motion walk1_subject1 --headless   # standalone Newton, no Isaac Lab
python tools/bench.py --robot rp1                                        # offline world-model/policy update benchmark
python deploy/export.py --robot rp1 --ckpt "$CK" --clip walk1_subject1 --out deploy/assets/rp1_walk1
```

`XXXXXX` is the iteration of a saved checkpoint (`train.py` writes every 2000 iterations; the eval
watcher scores each and appends one row to `logs/<run>/eval.csv`). Start new runs in a **fresh log
directory**: the existing `logs/rp1_lafan1` and `logs/rp1_lafan1_resume120000` runs predate the
acceleration-only-world-model + strided-goal rebase, and this branch refuses their checkpoints with
an explicit error (tag `legacy/pre-rebase-main` still loads them).

A new robot is one module exporting the profile contract listed in `supermimic/robot_registry.py`
(`ROBOT_CFG`, `JOINT_NAMES`, `TRACKED_BODIES`, `COM_BODY`, `motor_params`, `action_scale`,
`default_joint_pos_list`, paths) plus an entry in its `PROFILES`; nothing else needs to change.

The first iterations are slow while `torch.compile` builds its kernels (cached in `.cache/`).

To resume an interrupted run, pass `--resume logs/<previous-run>/last.pt` with the original robot
and training parameters. Use a fresh log directory to keep the interrupted run's metrics. The
trainer restores model and optimizer states, then collects fresh transitions for its replay buffer.
`--ckpt_every 2000 --snapshot_every 20000` refreshes the full recovery checkpoint every 2,000
iterations and retains a numbered evaluation snapshot every 20,000. By default both intervals are
equal.

## Result (RP1, 77 clips, one RTX 4090)

The RP1 training history on this machine (`logs/rp1_lafan1` + `logs/rp1_lafan1_resume120000`, two
segments, 320,000 iterations) predates the strided-goal rebase, so its checkpoints do not load on
the current branch and no post-rebase evaluation table exists yet — a fresh run produces
`eval.csv` per checkpoint automatically. The strongest verified pre-rebase datapoint: checkpoint
`026000` tracked **all 12 walking clips from frame zero** (ad-hoc eval via `--motion_dir` subsets;
same protocol as `evaluate.py`). The RP1 profile uses 28 actions, tracks 14 bodies and shares every
hyperparameter with the paper comparison; each robot needs its own checkpoints.

## Implementation (paper section -> file)

* RoboParty RP1 (28 DoF): PD gains, armatures and the standing pose loaded from PartyMimic,
  capsule-collision MJCF, root body `base_link`, CoM body `waist_yaw_link`, action scale
  0.25·τmax/Kp per joint, 14 tracked bodies — `supermimic/rp1.py` (profile contract:
  `supermimic/robot_registry.py`).
* Reference library: 30 -> 50 Hz resampling, finite-difference velocities, FK of 14 tracked bodies,
  1 s bins — `supermimic/motion.py`, differentiable torch FK `supermimic/kinematics.py`
  (matches the simulator's link poses/velocities to 1e-6).
* MDP (App. A): observation (q−q0, q̇, IMU ω, projected gravity, a_{t−1}; 10-frame history; Table A.1
  noise), goal = 10 future reference frames 5 steps apart (~0.9 s lookahead), BeyondMimic tracking reward without the
  self-collision term and joint-limit weight −2, termination |e_z|>0.25 m or e_tilt>0.8, sim context
  ξ = (friction U[0.3,1.2], joint offsets U[±0.01], torso CoM offset) — `supermimic/mdp.py`.
* Simulator wrapper with return-based reset sampling (50% uniform / 40% softmax(−25 G_b/G_max) /
  10% past-softmax) — `supermimic/env.py`.
* World model f_ω: MLP(2048,2048,2048) on heading-invariant state features + action + ξ, predicting
  only acceleration-level increments (root linear/angular velocity, joint velocity); positions and
  rotation are integrated analytically; fit on k=8-step autoregressive windows (Eq. 1) with fixed
  per-group nominal errors; analytic reward,
  observation and termination heads — `supermimic/networks.py`, `supermimic/train.py`.
* Policy: motion encoder MLP(2048,1024,512,256)->z∈R^32 (tanh), shared decoder
  MLP(2048,1024,512,256); critic MLP(256,128); all MLPs use LayerNorm + GELU. BPTT over H=32 imagined steps from replay-buffer
  states with a soft survival weight and critic bootstrap (Eq. 2); critic on GAE(λ=0.95) targets
  (Eq. 3), 5 epochs × 4 minibatches.
* Hyperparameters as Table A.5: 4096 envs, buffer 1000 steps/env, action noise N(0, 0.1²),
  UTD 0.4 (2.5 vectorized sim steps per iteration), 10 WM batches of 2048 windows per iteration,
  4096 imagined rollouts, Adam lr 2e-4 (policy β=(0.9,0.95)), cosine decay to 0.03× over 250k
  iterations, grad clip 1.0 (+ element-wise 0.1 for the policy), γ=0.99.
* Evaluation (App. F.1): each clip once from its first frame, friction 1.0, no DR/noise,
  deterministic policy; failure = training termination — `supermimic/evaluate.py`.
* Retargeting (human BVH -> robot CSV): per-link scaling, warm-started damped least squares
  against the RP1 MJCF, per-clip ground estimate and collision-height correction; the method is
  documented with the chapter courseware and in `tools/retarget_rp1.py`.

## Deviations / choices not specified by the paper

* **Self-collisions disabled** in the simulator (speed); robot–ground contacts use the collision
  primitives shipped with the model (RP1: capsules).
* **bf16 autocast for MLP matmuls** (paper: TF32); all
  state integration, FK and rewards stay fp32.
* Reward, observation and termination heads are **analytic** (allowed by §3.2); termination in
  imagination is a sigmoid-softened version of the hard thresholds.
* The policy's goal contains, per future frame, the reference root orientation relative to the
  robot root (6D), i.e. BeyondMimic's `motion_anchor_ori_b` — IMU-observable; no global position.
  The critic additionally sees the relative root position.
* 500 world-model-only warm-up iterations before policy updates start.
* Torso-CoM and friction are randomized once per environment at start-up (BeyondMimic's
  start-up events); joint offsets are resampled every episode. Episodes time out after 10 s or at
  the clip end (bootstrapped, not terminal).
* Do not run under a virtual-memory `ulimit -v`: Isaac Lab + Warp reserve ~430 GB of *virtual*
  address space (CUDA VA reservations; RSS ~3 GB) and Warp's CUDA-graph capture needs its mempool,
  which cannot initialize under such a limit. Cap memory with the container's cgroup
  (`--memory`) instead. Rootless docker ignores `--cpuset-cpus`; pin CPUs with `taskset`
  (`CPUS=...` in `run_train.sh`).
* Asset import: the kit-less URDF/MJCF importers fail inside a running Isaac Lab process
  (`PhysxJointAPI` schema not registered), so the USD is converted once, offline, by
  `tools/mjcf_to_usd.py` (registers the importer's schema plugin first) and spawned with
  `UsdFileCfg(variants={"Physics": "mujoco"})`.

## Changes

**2026-11-11** — after comparing with the official release (`HybridRobotics/supermimic`), adopted what
looked sound and verified it on the 40-clip reference run (archived figures in `results/`): acceleration-only world
model with analytic integration and a nominal-error-weighted loss (root velocities also supervised);
strided goal window (~0.9 s lookahead instead of 0.2 s) with the robot-relative reference orientation
per frame; LayerNorm + GELU in all networks; critic values clamped to the maximum attainable return;
optional `--optimizer muon` (off by default, untested). Result: 0/40 failed clips at 0.95 h instead of 1.31 h,
return 0.842 instead of 0.829. One run per version, so the size of the gain is indicative only.

**2026-12-01** — this working copy rebased onto upstream `2a26b2f` (the strided-goal protocol above)
and RoboParty RP1 became the primary robot documented here: LAFAN1->RP1 retargeting, per-robot
profiles and vendored model assets (`assets/rp1/`), multi-run plotting. Checkpoints from the
pre-rebase runs are refused with an explicit error instead of being silently mis-shaped; they stay
reachable on the tag `legacy/pre-rebase-main`.

## Attribution and licenses

* Method: Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, K. Sreenath,
  *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*,
  CoRL 2026, arXiv:2610.28480. This code is an independent re-implementation, not affiliated with
  the authors.
* Isaac Lab (BSD-3-Clause), Newton and MuJoCo-Warp (Apache-2.0) are used unmodified.
* LAFAN1 motions (Ubisoft La Forge): CC BY-NC-ND 4.0. The RP1 CSVs are derived from the original
  Ubisoft BVH clips and inherit the same non-commercial license; neither BVHs nor retargeted CSVs
  are redistributed here.
* RP1 model description and meshes: RoboParty (repositories `PartyMimic` and `rp1_description`),
  vendored into `assets/rp1/` under the shipped license.
* Retargeting reads code and the IK mapping template from [GMR](https://github.com/YanjieZe/GMR)
  (MIT); only the LAFAN1 BVH utilities and the mapping configuration are used, GMR's Python
  dependencies are not required.
* The archived demo GIF shows the reference motions for illustration only and is not covered by
  this repository's MIT license.

## License

The code in this repository is released under the [MIT License](LICENSE).

Copyright (c) 2026 ETH Zurich, Chong Zhang.

### On-robot deployment notes (RP1)

`deploy/export.py --robot rp1` writes the ONNX policy and per-clip motion files (obs 90, goal 710,
28 actions; the goal is rebuilt per step from the IMU rotation, so exported npz files carry
`goal_static`/`goal_window_R`, not a static goal array). Running on RP1 hardware needs a RoboParty
low-level controller port — the SDK bring-up described in `deploy/README.md` targets the earlier
reference robot.

The RP1 profile loads the capsule-collision model, PD gains and standing pose from PartyMimic. It
uses 28 actions and tracks 14 bodies. Each robot needs its own checkpoints.
