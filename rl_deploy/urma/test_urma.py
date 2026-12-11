import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from bosdyn.api.robot_state_pb2 import RobotStateStreamResponse

from rl_deploy.orbit.arm_motion import from_manifest
from rl_deploy.orbit.ee_kinematics import ArmKinematics
from rl_deploy.orbit.onnx_command_generator import OnnxControllerContext
from rl_deploy.spot.constants import JOINT_LIMITS, ORDERED_JOINT_NAMES_SPOT
from rl_deploy.urma import bundle as urma_bundle
from rl_deploy.urma.arm_circle import ARM_STOW, ArmCircle, circle_points
from rl_deploy.urma.command_generator import UrmaCommandGenerator

DESCRIPTION = Path(urma_bundle.__file__).resolve().parent / "spot_description.json"


class _Node:
    def __init__(self, name):
        self.name = name


class _Session:
    """Stands in for onnxruntime: records the feeds, returns queued actions."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.feeds = []

    def get_inputs(self):
        return [_Node(n) for n in ("dynamic_joint_description", "dynamic_joint_state", "general_state")]

    def get_outputs(self):
        return [_Node("actions")]

    def run(self, _outputs, feeds):
        self.feeds.append({k: np.array(v, copy=True) for k, v in feeds.items()})
        return [np.array([self.actions.pop(0)], dtype=np.float32)]


def _write_bundle(directory):
    shutil.copyfile(DESCRIPTION, Path(directory) / DESCRIPTION.name)
    (Path(directory) / "policy.onnx").write_bytes(b"")
    manifest = {
        "model": {"file": "policy.onnx"},
        "control": {"period_s": 0.02, "action_scale": 0.3, "leg_kp": 60.0, "leg_kd": 1.5},
        "description": {
            "file": DESCRIPTION.name, "kp": 20.0, "kd": 0.5, "joint_max_velocity": 30.0, "mass_kg": 39.0,
        },
    }
    with open(Path(directory) / urma_bundle.MANIFEST, "w") as f:
        yaml.safe_dump(manifest, f)


def _state(bundle, leg_offset, velocity, angular_velocity):
    state = RobotStateStreamResponse()
    state.kinematic_state.odom_tform_body.rotation.w = 1.0
    angular = state.kinematic_state.velocity_of_body_in_odom.angular
    angular.x, angular.y, angular.z = angular_velocity
    state.joint_states.position.extend(list(bundle.nominal_joint_positions + leg_offset) + list(ARM_STOW))
    state.joint_states.velocity.extend([velocity] * 19)
    state.joint_states.load.extend([0.0] * 19)
    return state


class DescribeTest(unittest.TestCase):
    def test_joint_position_is_normalized_against_the_ground_shifted_bbox(self):
        robot = {
            "bbox": [[0.0, 0.0, 1.0], [2.0, 1.0, 2.0]],
            "joint_info": {"j": {"position": [2.0, 0.0, 1.5], "axis": [0.0, 1.0, 0.0], "init_qpos": 0.46,
                                 "torque_limit": 250.0, "range": [-0.46, 0.92]}},
            "foot_info": {"foot": {"bbox": [[-0.025] * 3, [0.025] * 3]}},
        }
        rows, context = urma_bundle.describe(robot, ["j"], kp=25.0, kd=0.5, action_scale=0.2,
                                             joint_max_velocity=35.0, mass=170.0)

        np.testing.assert_allclose(rows[0], [
            1.0, -1.0, 0.0,          # position: x max, y min, z middle of the bbox
            0.0, 1.0, 0.0,           # axis
            0.1, -0.5, 1.0, -0.1, 0.2,  # nominal, torque, velocity, lower, upper
            -0.5, -0.5, -0.5,        # kp, kd, action scale
            1.0,                     # mass
            1.0, 0.0, 0.0,           # bbox dimensions 2 x 1 x 1
        ], atol=1e-6)
        np.testing.assert_allclose(context, [-0.5, -0.5, -0.5, 1.0, 1.0, 0.0, 0.0, 1 / 15 - 1, -0.8, -0.8, -0.8],
                                   atol=1e-6)

    def test_spot_description_stays_inside_the_unit_box(self):
        with tempfile.TemporaryDirectory() as directory:
            _write_bundle(directory)
            bundle = urma_bundle.load_bundle(directory)

        self.assertEqual(bundle.joint_description.shape, (12, 18))
        self.assertTrue((np.abs(bundle.joint_description[:, :3]) <= 1.0).all())
        np.testing.assert_allclose(bundle.nominal_joint_positions[:3], [0.1, 0.8, -1.5])
        np.testing.assert_allclose(bundle.nominal_joint_positions[6:9], [0.1, 1.0, -1.5])


class CliTest(unittest.TestCase):
    def test_rejects_wbc_and_trained_arm_tiers(self):
        with self.assertRaisesRegex(ValueError, "without --wbc"):
            urma_bundle.check_cli(True, "off")
        with self.assertRaisesRegex(ValueError, "off or circle"):
            urma_bundle.check_cli(False, "easy")

    def test_circle_is_rejected_for_other_bundles(self):
        with self.assertRaisesRegex(ValueError, "URMA bundles only"):
            from_manifest({"arm": {}}, "circle")


class UrmaCommandGeneratorTest(unittest.TestCase):
    def _generator(self, actions, arm="off"):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory)
        _write_bundle(directory)
        bundle = urma_bundle.load_bundle(directory)
        session = _Session(actions)
        context = OnnxControllerContext()
        with patch("rl_deploy.urma.policy.ort.InferenceSession", return_value=session):
            generator = UrmaCommandGenerator(context, bundle, arm=arm)
        return generator, bundle, session, context

    def test_feeds_match_the_training_observation(self):
        first = np.linspace(-1.0, 1.0, 12)
        generator, bundle, session, context = self._generator([first, np.zeros(12)])
        context.velocity_cmd = [0.4, -0.2, 0.3]
        context.latest_state = _state(bundle, 0.23, 0.7, (5.0, -10.0, 100.0))

        generator()
        generator()

        before, after = session.feeds
        np.testing.assert_allclose(after["dynamic_joint_description"][0], bundle.joint_description)
        np.testing.assert_allclose(after["dynamic_joint_state"][0, :, 0], np.full(12, 0.05), atol=1e-6)
        np.testing.assert_allclose(after["dynamic_joint_state"][0, :, 1], np.full(12, 0.02), atol=1e-6)
        np.testing.assert_allclose(before["dynamic_joint_state"][0, :, 2], np.zeros(12))
        np.testing.assert_allclose(after["dynamic_joint_state"][0, :, 2], first / 10.0, atol=1e-6)
        np.testing.assert_allclose(
            after["general_state"][0],
            np.concatenate([[0.1, -0.2, 1.0], [0.4, -0.2, 0.3], [0.0, 0.0, -1.0], bundle.general_context]),
            atol=1e-6,
        )

    def test_targets_are_nominal_plus_scaled_action_clipped_to_limits(self):
        action = np.array([1.0] * 11 + [100.0])
        generator, bundle, _session, context = self._generator([action] * 5)
        context.latest_state = _state(bundle, 0.0, 0.0, (0.0, 0.0, 0.0))

        protos = [generator() for _ in range(5)]

        position = np.array(protos[0].joint_command.position)
        np.testing.assert_allclose(position[:11], bundle.nominal_joint_positions[:11] + 0.3, atol=1e-6)
        self.assertAlmostEqual(position[11], JOINT_LIMITS[ORDERED_JOINT_NAMES_SPOT[11]]["upper"])
        np.testing.assert_allclose(position[12:], ARM_STOW)
        self.assertEqual(list(protos[0].joint_command.gains.k_q_p[:12]), [60.0] * 12)
        self.assertEqual(list(protos[0].joint_command.gains.k_qd_p[:12]), [1.5] * 12)
        self.assertEqual(len(protos[3].joint_command.gains.k_q_p), 0)

    def test_circle_waits_for_the_operator(self):
        generator, bundle, _session, context = self._generator([np.zeros(12)] * 3, arm="circle")
        context.latest_state = _state(bundle, 0.0, 0.0, (0.0, 0.0, 0.0))

        self.assertTrue(context.stow_mode)
        np.testing.assert_allclose(generator().joint_command.position[12:], ARM_STOW)
        context.stow_mode = False
        released = np.array(generator().joint_command.position[12:])
        self.assertFalse(np.allclose(released, ARM_STOW))


class ArmCircleTest(unittest.TestCase):
    def test_trajectory_puts_the_gripper_on_the_circle(self):
        circle = ArmCircle(step_dt=0.02, ramp_s=0.1)
        kinematics = ArmKinematics()

        reached = np.array([kinematics.body_frame_pose(q)[0] for q in circle.trajectory])

        np.testing.assert_allclose(reached, circle_points(0.02), atol=1e-4)

    def test_ramps_from_measured_through_circle_and_back_to_stow(self):
        circle = ArmCircle(step_dt=0.02, ramp_s=0.1)
        measured = np.array(ARM_STOW) + 0.1

        ramp = [circle.step(False, measured) for _ in range(5)]
        loop = [circle.step(False, measured) for _ in range(3)]
        back = [circle.step(True, measured) for _ in range(5)]

        np.testing.assert_allclose(ramp[0], measured + 0.2 * (circle.trajectory[0] - measured), atol=1e-12)
        np.testing.assert_allclose(ramp[-1], circle.trajectory[0], atol=1e-12)
        np.testing.assert_allclose(loop, circle.trajectory[1:4], atol=1e-12)
        np.testing.assert_allclose(back[0], loop[-1] + 0.2 * (np.array(ARM_STOW) - loop[-1]), atol=1e-12)
        np.testing.assert_allclose(back[-1], ARM_STOW, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
