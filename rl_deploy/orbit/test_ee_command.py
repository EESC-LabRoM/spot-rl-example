import unittest

import numpy as np

from rl_deploy.orbit.ee_command import (
    CIRCLE_CENTER,
    CIRCLE_RADIUS,
    CONTRACT,
    EeCommand,
)


def _manifest(**overrides):
    ee = {
        **CONTRACT,
        "speed_range": [0.1, 0.1],
        "hold_range_s": [0.0, 0.0],
        "twist_clip": [1.0, 3.0],
        "lead_range_s": [0.1, 0.3],
        "goal_poses": [
            {"index": 1, "position": [0.8, 0.0, 0.4], "quaternion": [0.0, 0.0, 0.0, 1.0]},
        ],
    }
    ee.update(overrides)
    return {"ee_command": ee}


class EeCommandTest(unittest.TestCase):
    def test_manifest_without_ee_block_is_rejected(self):
        with self.assertRaises(ValueError):
            EeCommand.from_manifest({})

    def test_manifest_missing_trajectory_law_is_rejected(self):
        manifest = _manifest()
        del manifest["ee_command"]["lead_range_s"]
        with self.assertRaises(ValueError):
            EeCommand.from_manifest(manifest)

    def test_older_task_frame_is_rejected(self):
        with self.assertRaises(ValueError):
            EeCommand.from_manifest(_manifest(frame="base"))
        with self.assertRaises(ValueError):
            EeCommand.from_manifest(_manifest(orientation_frame="arm_link_fngr"))

    def test_twist_closes_the_gap_to_the_look_ahead_waypoint(self):
        command = EeCommand.from_manifest(_manifest(hold_range_s=[5.0, 5.0]))
        measured = np.array([0.5, 0.0, 0.3])
        identity = np.array([0.0, 0.0, 0.0, 1.0])
        out = command.step(measured, identity)
        np.testing.assert_allclose(out["ee_goal_position"], [0.8, 0.0, 0.4])
        np.testing.assert_allclose(out["ee_goal_orientation"], [1, 0, 0, 0, 1, 0], atol=1e-12)
        lead = command.elapsed + command.lead_s / command.step_dt
        waypoint = measured + lead / command.traj_steps * (command.goal_pos - measured)
        np.testing.assert_allclose(out["ee_twist_commands"][:3], (waypoint - measured) / 0.2)
        np.testing.assert_allclose(out["ee_twist_commands"][3:], 0.0, atol=1e-12)

    def test_twist_is_clipped(self):
        command = EeCommand.from_manifest(_manifest(twist_clip=[0.05, 0.1]))
        out = command.step(np.array([-2.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]))
        np.testing.assert_array_less(np.abs(out["ee_twist_commands"][:3]), 0.05 + 1e-9)
        np.testing.assert_array_less(np.abs(out["ee_twist_commands"][3:]), 0.1 + 1e-9)

    def test_slerp_is_constant_speed(self):
        command = EeCommand.from_manifest(_manifest(
            goal_poses=[{"index": 1, "position": [0.5, 0.0, 0.3],
                         "quaternion": [1.0, 0.0, 0.0, 0.0]}],
            speed_range=[1e-3, 1e-3], hold_range_s=[5.0, 5.0],
        ))
        identity = np.array([0.0, 0.0, 0.0, 1.0])
        command.step(np.array([0.5, 0.0, 0.3]), identity)
        command.traj_steps = 4.0
        command.elapsed = 0.0
        command.step(np.array([0.5, 0.0, 0.3]), identity)
        self.assertAlmostEqual(float(command.target_quat[0]), np.sin(np.pi / 8), places=9)

    def test_circle_mode_walks_the_demo_circle(self):
        command = EeCommand.from_manifest(_manifest(), mode="circle")
        measured = np.array(CIRCLE_CENTER)
        points = [command.step(measured, np.array([0.0, 0.0, 0.0, 1.0]))["ee_goal_position"]
            for _ in range(400)]
        offsets = np.array(points) - np.array(CIRCLE_CENTER)
        np.testing.assert_allclose(offsets[:, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), CIRCLE_RADIUS, atol=1e-12)
        np.testing.assert_allclose(points[-1], points[0], atol=1e-2)

    def test_stow_stops_circle_and_release_approaches_from_measured_pose(self):
        stow = np.array([0.474, 0.0, 0.278])
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        manifest = _manifest()
        manifest["ee_command"]["goal_poses"].append(
            {"index": -1, "position": stow, "quaternion": quat})
        command = EeCommand.from_manifest(manifest, mode="circle")
        for _ in range(450):
            held = command.step(stow, quat, stow=True)
        np.testing.assert_allclose(held["ee_goal_position"], stow)
        np.testing.assert_allclose(held["ee_twist_commands"], 0.0)

        released = command.step(stow, quat)
        np.testing.assert_allclose(released["ee_goal_position"],
            np.array(CIRCLE_CENTER) + [0.0, 0.0, CIRCLE_RADIUS], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(command.target_pos - stow), 0.002)
        previous = command.target_pos.copy()
        for _ in range(400):
            command.step(command.target_pos, quat)
            self.assertLess(np.linalg.norm(command.target_pos - previous), 0.0021)
            previous = command.target_pos.copy()
        self.assertAlmostEqual(np.linalg.norm(command.target_pos - CIRCLE_CENTER), CIRCLE_RADIUS)
        np.testing.assert_allclose(
            command.step(previous, quat, stow=True)["ee_goal_position"], stow)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            EeCommand.from_manifest(_manifest(), mode="spiral")

    def test_seeded_runs_are_reproducible(self):
        poses = [
            {"index": index, "position": [0.6 + 0.05 * index, 0.1 * index, 0.3],
             "quaternion": [0.0, 0.0, 0.0, 1.0]}
            for index in range(4)
        ]
        measured = np.array([0.5, 0.0, 0.3])
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        runs = []
        for _ in range(2):
            command = EeCommand.from_manifest(_manifest(goal_poses=poses), seed=7)
            runs.append([command.step(measured, quat)["ee_goal_position"].copy() for _ in range(30)])
        np.testing.assert_allclose(np.array(runs[0]), np.array(runs[1]))


if __name__ == "__main__":
    unittest.main()
