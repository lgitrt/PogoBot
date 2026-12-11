from contextlib import redirect_stdout
import csv
import math
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from io import StringIO
from unittest.mock import patch

import mujoco
import numpy as np

from motor_limits import EDULITE, RS05, L7015
from robot_parameters import RobotParameters, ScenarioParameters
from scenarios import (SCENARIOS, TaskController, _geom_bottom, _jump_qualifies, _leg_angles,
                       main, run_scenario, set_fallen_start)
from view_start import load_start


class ScenarioTest(unittest.TestCase):
    def test_leg_kinematics_place_wheel_at_requested_position(self):
        robot = RobotParameters()
        model, data = load_start(robot)
        height, forward = 0.22, 0.03
        hip, knee = _leg_angles(robot, height, forward)
        data.joint("left_hip_pitch").qpos[0] = hip
        data.joint("left_knee").qpos[0] = knee
        mujoco.mj_forward(model, data)
        wheel = data.xpos[model.body("left_wheel").id]
        hip_pos = data.xpos[model.body("left_hip_roll").id]
        np.testing.assert_allclose((wheel - hip_pos)[[0, 2]], [forward, -height], atol=1e-8)

    def test_fallen_start_resting_height_and_contact_dimensions(self):
        model, data = load_start()
        set_fallen_start(model, data)
        ground = model.geom("ground").id
        bottoms = [_geom_bottom(model, data, geom) for geom in range(model.ngeom) if geom != ground]
        self.assertAlmostEqual(min(bottoms), 0.0001)
        for _ in range(100):
            mujoco.mj_step(model, data)
        self.assertGreater(data.ncon, 0)
        self.assertTrue(all(contact.dim == 6 for contact in data.contact))

    def test_jump_requires_airborne_upright_both_wheels_and_knee_retraction(self):
        clearance = np.array([0.11, 0.10])
        knees = np.array([-1.0, -1.0])
        takeoff = np.array([-0.8, -0.8])
        self.assertTrue(_jump_qualifies(True, True, clearance, knees, takeoff, 0.10))
        self.assertFalse(_jump_qualifies(False, True, clearance, knees, takeoff, 0.10))
        self.assertFalse(_jump_qualifies(True, False, clearance, knees, takeoff, 0.10))
        self.assertFalse(_jump_qualifies(True, True, np.array([0.11, 0.09]), knees, takeoff, 0.10))
        self.assertFalse(_jump_qualifies(True, True, clearance, np.array([-1.0, -0.8]), takeoff, 0.10))

    def test_scenario_logs_delivered_force_and_saturation_not_just_requested_force(self):
        with patch.object(TaskController, "command", side_effect=lambda model, data: np.full(model.nu, 100.0)):
            result = run_scenario("crouch", RobotParameters(), replace(ScenarioParameters(), scenario_duration=0.1))
        self.assertFalse(result.passed)
        np.testing.assert_allclose(result.peak_request, 100)
        np.testing.assert_allclose(result.saturation_fraction, 1)
        limits = np.array([EDULITE.peak_torque, RS05.peak_torque, RS05.peak_torque, L7015.peak_torque] * 2)
        self.assertTrue(np.all(result.peak_torque <= limits + 1e-10))
        measured = np.array([row["left_knee_torque_Nm"] for row in result.samples])
        self.assertAlmostEqual(result.rms_torque[2], math.sqrt(float(np.mean(measured**2))))
        self.assertAlmostEqual(result.peak_torque[2], float(np.max(np.abs(measured))))

    def test_all_short_scenarios_fail_instead_of_claiming_success(self):
        targets = replace(ScenarioParameters(), scenario_duration=0.04)
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                result = run_scenario(scenario, RobotParameters(), targets)
                self.assertFalse(result.passed)
                self.assertEqual(len(result.samples), 20)
                self.assertTrue(np.all(np.isfinite(result.peak_torque)))

    def test_invalid_scenario_targets_are_rejected(self):
        for targets in (replace(ScenarioParameters(), turning_radius=0),
                        replace(ScenarioParameters(), walking_speeds=(0.2, 0.1)),
                        replace(ScenarioParameters(), walking_swing_clearance=0.3)):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                run_scenario("turn", RobotParameters(), targets)

    def test_cli_writes_time_history_with_overrides(self):
        targets = replace(ScenarioParameters(), scenario_duration=0.04)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trial.csv"
            args = ["scenarios.py", "crouch", "--voltage", "20", "--body-mass", "0.8",
                    "--friction", "0.6", "--timestep", "0.001", "--csv", str(path)]
            with patch("sys.argv", args), patch("scenarios.ScenarioParameters", return_value=targets):
                with redirect_stdout(StringIO()):
                    main()
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 40)
            self.assertAlmostEqual(float(rows[-1]["time_s"]), 0.04)
            self.assertIn("left_knee_request_Nm", rows[0])
            self.assertIn("left_knee_torque_Nm", rows[0])
            self.assertIn("left_knee_speed_rad_s", rows[0])


if __name__ == "__main__":
    unittest.main()
