import unittest
from dataclasses import replace
import math
from unittest.mock import patch

import mujoco
import numpy as np

from view_start import load_start, main
from robot_parameters import RobotParameters
from motor_limits import EDULITE, RS05, L7015, motor_gain, motoring_torque_limit


class StartingPoseTest(unittest.TestCase):
    def test_starting_pose_and_masses(self):
        model, data = load_start()
        self.assertEqual(model.nu, 8)
        self.assertEqual(model.nq, 15)
        self.assertAlmostEqual(float(sum(model.body_mass)), 2.8513759589, places=8)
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
        inner = params.link_radius - params.link_wall_thickness
        link_mass_per_meter = (params.link_material_density * math.pi *
                               (params.link_radius**2 - (1 - params.link_infill_fraction) * inner**2))
        expected_mass = (params.body_mass + 2 * (
            params.hip_roll_motor_mass + params.hip_pitch_motor_mass + params.knee_motor_mass
            + params.wheel_motor_mass + params.wheel_mass
            + link_mass_per_meter * (params.upper_leg_length + params.lower_leg_length)))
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
            ({"link_infill_fraction": 1.1}, "link_infill_fraction"),
            ({"link_wall_thickness": 0.02}, "link_wall_thickness"),
            ({"link_infill_fraction": 0.0, "link_wall_thickness": 0.0}, "printed link"),
            ({"supply_voltage": 25.2}, "supply_voltage"),
            ({"supply_voltage": 14.0}, "supply_voltage"),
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

    def test_motor_cylinders_are_aligned_with_the_joint_axes(self):
        model, data = load_start()
        for side in ("left", "right"):
            for joint, geom, radius, length in (
                ("hip_roll", "roll_motor", 0.023, 0.044),
                ("hip_pitch", "pitch_motor", 0.023, 0.044),
                ("knee", "knee_motor", 0.023, 0.044),
                ("wheel", "wheel_motor", 0.0345, 0.0339),
            ):
                with self.subTest(side=side, joint=joint):
                    geom_id = model.geom(f"{side}_{geom}").id
                    joint_id = model.joint(f"{side}_{joint}").id
                    self.assertEqual(model.geom_type[geom_id], mujoco.mjtGeom.mjGEOM_CYLINDER)
                    np.testing.assert_allclose(model.geom_size[geom_id, :2], [radius, length / 2])
                    cylinder_axis = data.geom_xmat[geom_id].reshape(3, 3)[:, 2]
                    self.assertAlmostEqual(abs(float(cylinder_axis @ data.xaxis[joint_id])), 1.0, places=8)

    def test_voltage_speed_limits_apply_to_actuator_forces(self):
        model, data = load_start()
        rpm_to_rad_s = 2 * math.pi / 60
        for joint, motor in (("hip_roll", EDULITE), ("hip_pitch", RS05),
                             ("knee", RS05), ("wheel", L7015)):
            actuator_id = model.actuator(f"left_{joint}").id
            dof = model.joint(f"left_{joint}").dofadr[0]
            for rpm, command in ((0, 100), (100, 100), (-100, -100),
                                 (1000, 100), (-1000, -100), (1000, -100), (-1000, 100)):
                with self.subTest(joint=joint, rpm=rpm, command=command):
                    mujoco.mj_resetData(model, data)
                    data.ctrl[actuator_id] = command
                    data.qvel[dof] = rpm * rpm_to_rad_s
                    mujoco.mj_forward(model, data)
                    limit = (motor.peak_torque if rpm * command < 0
                             else motoring_torque_limit(motor, 22.2, rpm * rpm_to_rad_s))
                    self.assertAlmostEqual(data.actuator_force[actuator_id], math.copysign(limit, command))
            mujoco.mj_resetData(model, data)
            data.ctrl[actuator_id] = 0.1
            mujoco.mj_forward(model, data)
            self.assertAlmostEqual(data.actuator_force[actuator_id], 0.1)

        model_18, data_18 = load_start(replace(RobotParameters(), supply_voltage=18.0))
        for m, d in ((model, data), (model_18, data_18)):
            m_id = m.actuator("left_knee").id
            dof = m.joint("left_knee").dofadr[0]
            d.qvel[:] = 0
            d.ctrl[:] = 0
            d.qvel[dof] = 150 * rpm_to_rad_s
            d.ctrl[m_id] = 5.5
            mujoco.mj_forward(m, d)
        self.assertGreater(data.actuator_force[model.actuator("left_knee").id],
                           data_18.actuator_force[model_18.actuator("left_knee").id])

    def test_selected_speed_curve_points_and_braking(self):
        model, data = load_start()
        rpm_to_rad_s = 2 * math.pi / 60
        knee = model.actuator("left_knee").id
        knee_dof = model.joint("left_knee").dofadr[0]
        data.ctrl[knee] = 9.0
        data.qvel[knee_dof] = 300 * 22.2 / 48 * rpm_to_rad_s
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(data.actuator_force[knee], 3.7)
        data.qvel[knee_dof] = -1000 * rpm_to_rad_s
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(data.actuator_force[knee], 5.5)

        wheel = model.actuator("left_wheel").id
        wheel_dof = model.joint("left_wheel").dofadr[0]
        data.ctrl[:] = 0
        data.qvel[:] = 0
        data.ctrl[wheel] = 3.8
        data.qvel[wheel_dof] = (805 * 22.2 / 24 - 225) * rpm_to_rad_s
        mujoco.mj_forward(model, data)
        self.assertAlmostEqual(data.actuator_force[wheel], 1.0)

    def test_refuses_to_override_external_gain_callback(self):
        def other_callback(model, data, actuator):
            return 1.0
        mujoco.set_mjcb_act_gain(other_callback)
        try:
            with self.assertRaisesRegex(RuntimeError, "another MuJoCo actuator-gain callback"):
                load_start()
            self.assertIs(mujoco.get_mjcb_act_gain(), other_callback)
        finally:
            mujoco.set_mjcb_act_gain(motor_gain)

    def test_viewer_uses_native_managed_controls(self):
        with patch("sys.argv", ["view_start.py"]), patch("mujoco.viewer.launch") as launch:
            main()
        model, data = launch.call_args.args
        self.assertEqual(model.nu, 8)
        self.assertEqual(data.time, 0)


if __name__ == "__main__":
    unittest.main()
