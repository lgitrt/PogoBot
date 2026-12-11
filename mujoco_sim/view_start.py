"""View the initial MuJoCo pose without advancing the simulation."""
import argparse
from pathlib import Path
import time

import mujoco


MODEL_PATH = Path(__file__).with_name("robot.xml")


def load_start():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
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
    model, data = load_start()
    print(f"Starting pose: {model.nu} actuators, {sum(model.body_mass):.3f} kg modeled mass.")
    print("Stationary pose only: no controller, motor limits or torque results.")
    if args.check:
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
