"""Whole-body path of the ONNX command generator: EE inputs, 19 targets, feedback and stow."""

import unittest
from unittest.mock import patch

import numpy as np
from bosdyn.api.robot_state_pb2 import RobotStateStreamResponse

from rl_deploy.orbit.ee_command import CONTRACT
from rl_deploy.orbit.onnx_command_generator import (
    OnnxCommandGenerator,
    OnnxControllerContext,
)
from rl_deploy.orbit.orbit_configuration import OrbitConfig
from rl_deploy.spot.constants import ORDERED_JOINT_NAMES_SPOT

DEFAULT_JOINTS = {
    "fl_hx": 0.12, "fl_hy": 0.5, "fl_kn": -1.0,
    "fr_hx": -0.12, "fr_hy": 0.5, "fr_kn": -1.0,
    "hl_hx": 0.12, "hl_hy": 0.5, "hl_kn": -1.0,
    "hr_hx": -0.12, "hr_hy": 0.5, "hr_kn": -1.0,
    "arm_sh0": 0.0, "arm_sh1": -0.9, "arm_el0": 1.8, "arm_el1": 0.0,
    "arm_wr0": -0.9, "arm_wr1": 0.0, "arm_f1x": -1.54,
}
STOW_TARGET = [0.0, -3.1415, 3.1415, 1.5655, 0.0, -1.5655, 0.0]
ARM_LIMIT_LOWER = [-2.61799, -3.14159, 0.0, -2.79253, -1.8326, -2.87989, -1.5708]
ARM_LIMIT_UPPER = [3.14159, 0.523599, 3.14159, 2.79253, 1.8326, 2.87979, 0.0]

EE_INPUT_WIDTHS = {
    "ee_position": 3,
    "ee_orientation": 6,
    "ee_linear_velocity": 3,
    "ee_angular_velocity": 3,
    "ee_twist_commands": 6,
    "ee_goal_position": 3,
    "ee_goal_orientation": 6,
    "last_arm_actions": 7,
    "stow_mode": 1,
}


class _Node:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _WbcSession:
    """A 19-input, 19-action recurrent session shaped like the exported whole-body ONNX."""

    def __init__(self, arm_action=0.5):
        self.calls = []
        self.arm_action = arm_action
        self._inputs = [
            _Node("base_angular_velocity", [1, 3]),
            _Node("projected_gravity", [1, 3]),
            _Node("velocity_commands", [1, 3]),
            _Node("joint_positions", [1, 19]),
            _Node("joint_velocities", [1, 19]),
            _Node("last_actions", [1, 12]),
            _Node("height_commands", [1, 1]),
            _Node("base_orientation_commands", [1, 2]),
            _Node("foot_height_commands", [1, 4]),
        ]
        self._inputs += [_Node(name, [1, width]) for name, width in EE_INPUT_WIDTHS.items()]
        self._inputs.append(_Node("hidden_state", [2, "batch_size", 256]))
        self._outputs = [
            _Node("actions_output", ["batch_size", 19]),
            _Node("arm_actions_output", ["batch_size", 7]),
            _Node("next_hidden_state", [2, "batch_size", 256]),
        ]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, _names, inputs):
        self.calls.append({key: np.array(value, copy=True) for key, value in inputs.items()})
        legs = np.array([[DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[:12]]], dtype=np.float32)
        # Absolute arm targets, as the exported graph emits after its own clamp.
        arm = np.array([[DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:]]], dtype=np.float32)
        return [
            np.concatenate([legs, arm], axis=1),
            np.full((1, 7), self.arm_action, dtype=np.float32),
            inputs["hidden_state"] + 1.0,
        ]


def _config():
    gains = {name: 0.0 for name in ORDERED_JOINT_NAMES_SPOT}
    return OrbitConfig(
        gains, gains, dict(DEFAULT_JOINTS), 0.65, 0.2,
        arm_step={
            "mode": "residual_measured",
            "delta_scale": 0.25,
            "limit_lower": ARM_LIMIT_LOWER,
            "limit_upper": ARM_LIMIT_UPPER,
            "reset": [DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:]],
            "stow_mode": {"target": STOW_TARGET, "ramp_s": 3.0, "observation_index": 103},
        },
        ee_command={
            **CONTRACT,
            "speed_range": [0.1, 0.1],
            "hold_range_s": [1.0, 1.0],
            "twist_clip": [1.0, 3.0],
            "lead_range_s": [0.1, 0.3],
            "goal_poses": [
                {"index": 1, "position": [0.8, 0.0, 0.4], "quaternion": [0.0, 0.0, 0.0, 1.0]},
                {"index": -1, "position": [0.474, 0.0, 0.278],
                 "quaternion": [0.0, 0.0, 0.0, 1.0]},
            ],
        },
    )


def _state():
    state = RobotStateStreamResponse()
    state.kinematic_state.odom_tform_body.rotation.w = 1.0
    state.joint_states.position.extend(
        DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT
    )
    state.joint_states.velocity.extend([0.0] * 19)
    state.joint_states.load.extend([0.0] * 19)
    state.joint_states.acquisition_timestamp.seconds = 1
    return state


def _generator(config=None, session=None, stow=False):
    session = session or _WbcSession()
    context = OnnxControllerContext()
    context.latest_state = _state()
    context.stow_mode = stow
    with patch(
        "rl_deploy.orbit.onnx_command_generator.ort.InferenceSession",
        return_value=session,
    ):
        generator = OnnxCommandGenerator(
            context, config or _config(), "policy.onnx", False, wbc=True
        )
    context.stow_mode = stow
    return generator, session, context


def _generator_start(mode):
    session = _WbcSession()
    context = OnnxControllerContext()
    context.latest_state = _state()
    with patch(
        "rl_deploy.orbit.onnx_command_generator.ort.InferenceSession",
        return_value=session,
    ):
        generator = OnnxCommandGenerator(
            context, _config(), "policy.onnx", False, wbc=True, wbc_start=mode
        )
    return generator, context


class WbcCommandGeneratorTest(unittest.TestCase):
    def test_locomotion_path_is_unchanged_by_default(self):
        session = _WbcSession()
        context = OnnxControllerContext()
        with patch(
            "rl_deploy.orbit.onnx_command_generator.ort.InferenceSession",
            return_value=session,
        ):
            generator = OnnxCommandGenerator(context, _config(), "policy.onnx", False)
        self.assertFalse(generator.wbc)
        self.assertIsNone(generator._ee_command)
        with self.assertRaisesRegex(ValueError, r"shape \(12,\)"):
            generator._deployment_action([0.0] * 19)

    def test_wbc_requires_the_arm_step_contract(self):
        config = _config()
        config.arm_step = None
        with self.assertRaisesRegex(ValueError, "arm_step"):
            _generator(config=config)

    def test_wbc_refuses_to_share_the_arm_with_arm_motion(self):
        session = _WbcSession()
        with patch(
            "rl_deploy.orbit.onnx_command_generator.ort.InferenceSession",
            return_value=session,
        ):
            with self.assertRaisesRegex(ValueError, "arm_motion"):
                OnnxCommandGenerator(
                    OnnxControllerContext(), _config(), "policy.onnx", False,
                    wbc=True, arm_motion=object(),
                )

    def test_ee_inputs_have_the_declared_widths(self):
        generator, _session, context = _generator()
        inputs = generator.collect_inputs(context.latest_state, generator._config)
        for name, width in EE_INPUT_WIDTHS.items():
            self.assertIn(name, inputs)
            self.assertEqual(inputs[name].shape, (1, width), name)
            self.assertEqual(inputs[name].dtype, np.float32, name)

    def test_stow_bit_follows_the_operator_request(self):
        generator, _session, context = _generator(stow=True)
        inputs = generator.collect_inputs(context.latest_state, generator._config)
        self.assertEqual(float(inputs["stow_mode"][0, 0]), 1.0)
        context.stow_mode = False
        inputs = generator.collect_inputs(context.latest_state, generator._config)
        self.assertEqual(float(inputs["stow_mode"][0, 0]), 0.0)

    def test_measured_ee_position_matches_forward_kinematics(self):
        generator, _session, context = _generator()
        body_z = context.latest_state.kinematic_state.odom_tform_body.position
        expected = generator._arm_kinematics.body_frame_pose(
            [DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:]]
        )[0]
        for ground_z in (0.0, 1.7):
            with self.subTest(ground_z=ground_z):
                context.ground_z = ground_z
                body_z.z = ground_z + generator._config.height_command
                inputs = generator.collect_inputs(context.latest_state, generator._config)
                np.testing.assert_allclose(inputs["ee_position"][0], expected, atol=1e-5)
                body_z.z += 0.04
                inputs = generator.collect_inputs(context.latest_state, generator._config)
                np.testing.assert_allclose(
                    inputs["ee_position"][0], expected + [0.0, 0.0, 0.04], atol=1e-5
                )

    def test_full_step_commands_nineteen_joints_and_splits_the_feedback(self):
        generator, session, context = _generator()
        proto = generator()

        self.assertEqual(len(proto.joint_command.position), 19)
        np.testing.assert_allclose(
            list(proto.joint_command.position),
            [DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[:-1]] + [0.0],
            atol=1e-5,
        )
        # `last_actions` stays 12 wide; the arm feeds its normalized action back instead.
        self.assertEqual(len(generator._last_action), 12)
        np.testing.assert_allclose(generator._last_arm_action, [session.arm_action] * 7)

        generator()
        np.testing.assert_allclose(
            session.calls[1]["last_arm_actions"][0], [session.arm_action] * 7
        )
        np.testing.assert_allclose(
            session.calls[1]["last_actions"][0],
            [DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[:12]],
            atol=1e-5,
        )

    def test_stow_ramps_to_the_folded_target_and_holds(self):
        generator, _session, context = _generator(stow=True)
        first = np.array(list(generator().joint_command.position)[12:])
        measured = np.array([DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:]])
        # One step of a 3 s ramp: moved off the measured pose, nowhere near the target yet.
        self.assertGreater(np.abs(first - measured).max(), 0.0)
        self.assertGreater(np.abs(first - np.array(STOW_TARGET)).max(), 0.5)

        for _ in range(200):
            last = np.array(list(generator().joint_command.position)[12:])
        np.testing.assert_allclose(last, STOW_TARGET, atol=1e-6)

    def test_releasing_stow_hands_the_arm_back_to_the_policy(self):
        generator, _session, context = _generator(stow=True)
        for _ in range(10):
            generator()
        context.stow_mode = False
        arm = np.array(list(generator().joint_command.position)[12:])
        np.testing.assert_allclose(
            arm, [DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:-1]] + [0.0],
            atol=1e-5,
        )

    def test_arm_targets_are_clipped_to_the_manifest_limits(self):
        generator, _session, _context = _generator()
        wild = np.full(7, 100.0)
        np.testing.assert_allclose(
            generator._arm_targets(wild, np.zeros(7)), ARM_LIMIT_UPPER, atol=1e-9
        )
        np.testing.assert_allclose(
            generator._arm_targets(-wild, np.zeros(7)), [*ARM_LIMIT_LOWER[:-1], 0.0],
        )

    def test_start_state_selects_who_owns_the_arm(self):
        stowed, context = _generator_start("stow")
        self.assertTrue(context.stow_mode)
        arm = np.array(list(stowed().joint_command.position)[12:])
        self.assertEqual(arm[-1], 0.0)
        ready = np.array([DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:-1]])
        np.testing.assert_allclose(
            arm[:-1], ready + (np.array(STOW_TARGET[:-1]) - ready) / 150.0,
            atol=1e-6,
        )

        released, context = _generator_start("policy")
        self.assertFalse(context.stow_mode)
        np.testing.assert_allclose(
            list(released().joint_command.position)[12:],
            [DEFAULT_JOINTS[name] for name in ORDERED_JOINT_NAMES_SPOT[12:-1]] + [0.0],
            atol=1e-5,
        )

    def test_unknown_start_state_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "start state"):
            _generator_start("halfway")


if __name__ == "__main__":
    unittest.main()
