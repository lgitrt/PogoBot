import unittest
from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np

from view_start import load_start, main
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
            ({"knee_rotor_inertia": -1e-5}, "knee_rotor_inertia"),
            ({"knee_gear_ratio": 0.0}, "knee_gear_ratio"),
            ({"wheel_frictionloss": -0.1}, "wheel_frictionloss"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                load_start(replace(params, **changes))

    def test_passive_fall_has_ground_contacts_and_no_motor_torque(self):
        model, data = load_start()
        initial_height = float(data.qpos[2])
        initial_knee = float(data.joint("left_knee").qpos[0])
        for _ in range(1000):
            mujoco.mj_step(model, data)
        self.assertAlmostEqual(data.time, 2.0, delta=model.opt.timestep * 2)
        self.assertLess(float(data.qpos[2]), initial_height - 0.1)
        self.assertGreater(abs(float(data.joint("left_knee").qpos[0]) - initial_knee), 0.1)
        np.testing.assert_array_equal(data.ctrl, 0)
        np.testing.assert_array_equal(data.actuator_force, 0)
        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertGreater(data.ncon, 0)
        ground_id = model.geom("ground").id
        contacts = [(c.geom1, c.geom2) for c in data.contact]
        self.assertTrue(all(ground_id in pair for pair in contacts))
        self.assertTrue(any(model.geom("left_knee_motor").id in pair
                            or model.geom("right_knee_motor").id in pair for pair in contacts))

    def test_per_joint_reflected_inertia(self):
        params = replace(RobotParameters(), knee_rotor_inertia=0.0001, knee_gear_ratio=5,
                         knee_frictionloss=0.03)
        model, data = load_start(params)
        for side in ("left", "right"):
            joint = model.joint(f"{side}_knee")
            dof = joint.dofadr[0]
            self.assertAlmostEqual(model.dof_armature[dof], 0.0001 * 5**2)
            self.assertAlmostEqual(model.dof_frictionloss[dof], 0.03)

    def test_native_reset_restores_configured_pose(self):
        params = replace(RobotParameters(), upper_leg_length=0.16, lower_leg_length=0.14,
                         starting_hip_height=0.24, track_width=0.2, wheel_radius=0.06)
        model, data = load_start(params)
        original_qpos = data.qpos.copy()
        original_xpos = data.xpos.copy()
        for _ in range(500):
            mujoco.mj_step(model, data)
        self.assertGreater(data.time, 0)
        data.ctrl[:] = 1
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.qpos, original_qpos, atol=1e-12)
        np.testing.assert_allclose(data.xpos, original_xpos, atol=1e-12)
        np.testing.assert_array_equal(data.qvel, 0)
        np.testing.assert_array_equal(data.ctrl, 0)
        self.assertEqual(data.time, 0)

    def test_viewer_uses_native_managed_controls(self):
        with patch("sys.argv", ["view_start.py"]), patch("mujoco.viewer.launch") as launch:
            main()
        model, data = launch.call_args.args
        self.assertEqual(model.nu, 8)
        self.assertEqual(data.time, 0)


if __name__ == "__main__":
    unittest.main()
