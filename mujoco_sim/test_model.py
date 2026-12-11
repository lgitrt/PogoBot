import unittest

import mujoco
import numpy as np

from view_start import load_start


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


if __name__ == "__main__":
    unittest.main()
