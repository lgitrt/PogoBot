import unittest
from dataclasses import replace

import mujoco
import numpy as np

from view_start import load_start
from robot_parameters import RobotParameters


class StartingPoseTest(unittest.TestCase):
    def test_starting_pose_and_masses(self):
        model, data = load_start()
        self.assertEqual(model.nu, 8)
        self.assertEqual(model.nq, 15)
        self.assertAlmostEqual(float(sum(model.body_mass)), 3.02, places=6)
        for side, y in (("left", 0.075), ("right", -0.075)):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wheel")
            self.assertGreaterEqual(body_id, 0)
            np.testing.assert_allclose(data.xpos[body_id], [0, y, 0.05], atol=1e-8)
            for joint in ("hip_roll", "hip_pitch", "knee", "wheel"):
                self.assertGreaterEqual(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_{joint}"), 0)
        self.assertTrue(np.all(np.isfinite(data.qfrc_bias)))

    def test_changed_parameters_update_both_legs_and_starting_pose(self):
        params = replace(RobotParameters(), upper_leg_length=0.16, lower_leg_length=0.14,
                         starting_hip_height=0.24, track_width=0.2, wheel_radius=0.06,
                         body_mass=0.8, hip_roll_motor_mass=0.3, sliding_friction=0.6)
        model, data = load_start(params)
        expected_mass = (params.body_mass + 2 * (
            params.hip_roll_motor_mass + params.hip_pitch_motor_mass + params.knee_motor_mass
            + params.wheel_motor_mass + params.wheel_mass
            + params.link_mass_per_meter * (params.upper_leg_length + params.lower_leg_length)))
        self.assertAlmostEqual(float(sum(model.body_mass)), expected_mass)
        for side, sign in (("left", 1), ("right", -1)):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wheel")
            np.testing.assert_allclose(data.xpos[body_id],
                                       [0, sign * params.track_width / 2, params.wheel_radius], atol=1e-8)
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_tire")
            self.assertAlmostEqual(model.geom_size[geom_id, 0], params.wheel_radius)
            self.assertAlmostEqual(model.geom_friction[geom_id, 0], params.sliding_friction)
        self.assertAlmostEqual(data.qpos[2], params.starting_hip_height + params.wheel_radius)

    def test_invalid_parameters_raise_clear_errors(self):
        params = RobotParameters()
        for changes, message in (
            ({"starting_hip_height": 0.3}, "starting_hip_height"),
            ({"upper_leg_length": 0}, "upper_leg_length"),
            ({"body_mass": float("nan")}, "body_mass"),
            ({"knee_range": (0.0, 1.0)}, "starting pose"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                load_start(replace(params, **changes))


if __name__ == "__main__":
    unittest.main()
