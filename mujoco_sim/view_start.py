"""Simulate the uncontrolled robot falling under gravity."""
import argparse
import time

import mujoco

from build_model import build_model
from robot_parameters import RobotParameters


def load_start(params: RobotParameters | None = None):
    model = build_model(params if params is not None else RobotParameters())
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "start")
    if key < 0:
        raise ValueError("Model has no 'start' keyframe")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    return model, data


def advance_simulation(model, data, accumulated: float, elapsed: float, paused: bool) -> float:
    if paused:
        return 0.0
    accumulated += min(elapsed, 0.1)
    while accumulated >= model.opt.timestep:
        mujoco.mj_step(model, data)
        accumulated -= model.opt.timestep
    return accumulated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="load and inspect the pose without a graphical viewer")
    parser.add_argument("--paused", action="store_true", help="show the initial pose without stepping physics")
    args = parser.parse_args()
    model, data = load_start()
    print(f"Starting pose: {model.nu} actuators, {sum(model.body_mass):.3f} kg modeled mass.")
    print("Passive motors (zero commanded torque); no controller or validated motor/thermal limits.")
    if args.check:
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        last_time = time.monotonic()
        accumulated = 0.0
        while viewer.is_running():
            now = time.monotonic()
            accumulated = advance_simulation(model, data, accumulated, now - last_time, args.paused)
            last_time = now
            viewer.sync()
            time.sleep(1 / 120)


if __name__ == "__main__":
    main()
