"""Inspect a retargeted 30 Hz RP1 CSV in the MuJoCo viewer."""
import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supermimic.robot_registry import mjcf_path

FPS = 30


def load_clip(csv):
    spec = mujoco.MjSpec.from_file(mjcf_path("rp1"))  # assets/rp1/ once vendored, else data/rp1_description/
    # The source model has no floor. A grid at world z=0 makes foot motion visible.
    grid = spec.add_texture(name="reference_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=128, height=128,
                            rgb1=[0.26, 0.29, 0.31], rgb2=[0.38, 0.41, 0.43])
    material = spec.add_material(name="reference_floor", texrepeat=[2, 2], texuniform=1)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = grid.name
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            material=material.name, contype=0, conaffinity=0)
    model = spec.compile()
    frames = np.loadtxt(csv, delimiter=",", ndmin=2)
    if not len(frames) or frames.shape[1] != model.nq or not np.isfinite(frames).all():
        raise ValueError(f"{csv}: expected finite rows with {model.nq} columns")
    frames[:, 3:7] = frames[:, [6, 3, 4, 5]]  # CSV xyzw -> MuJoCo wxyz
    return model, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    args = parser.parse_args()
    model, frames = load_clip(args.csv)
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    if not 0 <= args.start < len(frames) / FPS:
        parser.error("--start must be inside the clip")
    import mujoco.viewer as viewer

    data = mujoco.MjData(model)
    keys = SimpleQueue()
    frame = int(args.start * FPS)
    paused = False
    print(f"{args.csv.stem}: {len(frames)} frames at {FPS} Hz. P: pause/resume, [ / ]: step.")
    with viewer.launch_passive(model, data, key_callback=keys.put) as window:
        with window.lock():
            window.cam.distance = 2.8
            window.cam.azimuth = 135
            window.cam.elevation = -15
            window.opt.geomgroup[3] = 0  # hide RP1 collision primitives
        while window.is_running():
            tick = time.monotonic()
            try:
                while True:
                    key = keys.get_nowait()
                    if key == ord("P"):
                        paused = not paused
                    elif key in (ord("["), ord("]")):
                        paused = True
                        frame = (frame + (1 if key == ord("]") else -1)) % len(frames)
            except Empty:
                pass
            with window.lock():
                data.qpos[:] = frames[frame]
                data.time = frame / FPS
                mujoco.mj_forward(model, data)
                window.cam.lookat[:] = data.qpos[:3]
            window.sync()
            if not paused:
                frame = (frame + 1) % len(frames)
            delay = 1 / (FPS * args.speed) if not paused else 1 / 60
            time.sleep(max(0, delay - (time.monotonic() - tick)))


if __name__ == "__main__":
    main()
