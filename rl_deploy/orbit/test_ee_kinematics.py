import json
import unittest
from pathlib import Path

import numpy as np

from rl_deploy.orbit.ee_kinematics import (
    ARM_CHAIN,
    ArmKinematics,
    orientation_columns,
    quat_multiply,
    quat_to_matrix,
    yaw_quaternion,
)

FIXTURE = Path(__file__).resolve().parent / "testdata" / "ee_kinematics_fixture.json"
# faster.loco.locomanip.commands.EE_STOW_POS: the folded stow gripper position in the base frame,
# which training verified against its own model. Independent check on the parsed URDF chain.
STOW_JOINTS = [0.0, -3.1415, 3.1415, 1.5655, 0.0, -1.5655, 0.0]
STOW_POSITION = (0.474, 0.0, 0.278)


class ArmKinematicsTest(unittest.TestCase):
    def test_chain_matches_the_seven_arm_joints(self):
        self.assertEqual(
            [name for name, _offset, _axis in ARM_CHAIN],
            ["arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1", "arm_f1x"],
        )

    def test_forward_kinematics_reproduces_the_training_stow_position(self):
        position, _quat, _axes, _origins = ArmKinematics().body_frame_pose(STOW_JOINTS)
        np.testing.assert_allclose(position, STOW_POSITION, atol=1e-3)

    def test_jacobian_matches_finite_differences(self):
        kin = ArmKinematics()
        joints = np.array([0.3, -0.8, 1.4, 0.5, -0.4, 0.2, -1.0])
        linear, _angular = kin.jacobian(joints)
        step = 1e-6
        for index in range(len(joints)):
            perturbed = joints.copy()
            perturbed[index] += step
            forward = kin.body_frame_pose(perturbed)[0]
            backward = kin.body_frame_pose(joints)[0]
            np.testing.assert_allclose(
                (forward - backward) / step, linear[:, index], atol=1e-5
            )

    def test_observation_matches_the_simulator(self):
        """Every term is checked against the training env's own EE observation block, trot and
        crawl rollouts of the gold policies (faster contract v3 frame)."""
        kin = ArmKinematics()
        records = json.loads(FIXTURE.read_text())
        self.assertEqual({record["gait"] for record in records}, {"trot", "crawl"})
        for record in records:
            out = kin.observation(
                record["joint_positions"],
                record["joint_velocities"],
                record["base_quaternion"],
                record["base_angular_velocity_body"],
                record["base_height"],
                record["base_linear_velocity_world"],
                record["height_command"],
            )
            for name in ("ee_position", "ee_orientation", "ee_linear_velocity",
                    "ee_angular_velocity"):
                np.testing.assert_allclose(out[name], record[name], atol=1e-5, err_msg=name)

    def test_jaw_does_not_rotate_the_tracked_orientation(self):
        joints = np.array([0.3, -0.8, 1.4, 0.5, -0.4, 0.2, 0.0])
        closed = ArmKinematics().body_frame_pose(joints)
        joints[6] = -1.4
        opened = ArmKinematics().body_frame_pose(joints)
        np.testing.assert_allclose(opened[0], closed[0], atol=1e-12)
        np.testing.assert_allclose(opened[1], closed[1], atol=1e-12)

    def test_orientation_columns_are_the_frame_axes(self):
        quat = np.array([0.0, 0.0, np.sin(0.25), np.cos(0.25)])
        columns = orientation_columns(quat)
        matrix = quat_to_matrix(quat)
        np.testing.assert_allclose(columns[:3], matrix[:, 0], atol=1e-12)
        np.testing.assert_allclose(columns[3:], matrix[:, 1], atol=1e-12)

    def test_yaw_quaternion_is_yaw_only_and_fixes_pure_yaw(self):
        yaw = np.array([0.0, 0.0, np.sin(np.pi / 12), np.cos(np.pi / 12)])
        np.testing.assert_allclose(yaw_quaternion(yaw), yaw, atol=1e-12)

        # A tilted base still yields a rotation about world z alone: that is the task frame the
        # policy was trained in, so torso roll and pitch cannot move the EE target.
        roll_pitch = np.array([0.1, 0.2, 0.0])
        angle = float(np.linalg.norm(roll_pitch))
        axis = roll_pitch / angle
        tilt = np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])
        recovered = yaw_quaternion(quat_multiply(yaw, tilt))
        np.testing.assert_allclose(recovered[:2], [0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(recovered)), 1.0, places=12)
        matrix = quat_to_matrix(recovered)
        np.testing.assert_allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
