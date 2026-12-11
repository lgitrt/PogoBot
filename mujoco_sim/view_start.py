"""Simulate the uncontrolled robot falling under gravity."""
import argparse

import mujoco

from build_model import build_model
from motor_limits import MOTOR_CALLBACK_LOCK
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="load and inspect the pose without a graphical viewer")
    args = parser.parse_args()
    with MOTOR_CALLBACK_LOCK:
        model, data = load_start()
        print(f"Starting pose: {model.nu} actuators, {sum(model.body_mass):.3f} kg modeled mass.")
        print(f"Fixed ideal motor supply: {model.actuator_user[0, 1]:g} V. "
              "A full 6S LiPo reaches 25.2 V, above the L-7015's 24 V maximum.")
        print("Passive motors (zero commanded torque); torque-speed limits are approximate, thermal limits unmodeled.")
        if args.check:
            return

        import mujoco.viewer

        print("Use the viewer's pause/run and reset controls to operate the simulation.")
        mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
