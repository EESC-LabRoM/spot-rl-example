"""The URMA network and its observation/action contract, independent of the robot interface.

Observation (embodiment-scaling-laws `LocomotionEnv._get_observations` and
`utility_functions.one_policy_observation_to_inputs`):

    dynamic_joint_state[j] = [(q_j - q_nominal_j) / 4.6, qd_j / 35, previous_action_j / 10]
    general_state = [clip(base angular velocity / 50, -1, 1),  body frame
                     velocity command (vx, vy, yaw rate), unscaled,
                     projected gravity,
                     static robot context (bundle.general_context)]

Action: joint target = q_nominal + action_scale * action, per joint.
"""

import numpy as np
import onnxruntime as ort

INPUT_NAMES = ("dynamic_joint_description", "dynamic_joint_state", "general_state")
OUTPUT_NAME = "actions"


class UrmaPolicy:
    def __init__(self, policy_file, joint_description, general_context, nominal_joint_positions, action_scale):
        self._session = ort.InferenceSession(str(policy_file), providers=["CPUExecutionProvider"])
        inputs = {item.name for item in self._session.get_inputs()}
        outputs = {item.name for item in self._session.get_outputs()}
        if inputs != set(INPUT_NAMES) or OUTPUT_NAME not in outputs:
            raise ValueError(
                f"URMA ONNX must take {INPUT_NAMES} and return {OUTPUT_NAME!r}; "
                f"got inputs {sorted(inputs)}, outputs {sorted(outputs)}"
            )
        self.nominal = np.asarray(nominal_joint_positions, dtype=np.float64)
        joints = len(self.nominal)
        self.description = np.asarray(joint_description, dtype=np.float32).reshape(1, joints, -1)
        self.general_state = np.zeros((1, 9 + len(general_context)), dtype=np.float32)
        self.general_state[0, 9:] = general_context
        self.joint_state = np.zeros((1, joints, 3), dtype=np.float32)
        self.action_scale = float(action_scale)
        self.last_action = np.zeros(joints, dtype=np.float32)

    def __call__(self, joint_positions, joint_velocities, base_angular_velocity, projected_gravity,
                 velocity_command):
        """Joint position targets for this step; inputs in the description's joint order, body frame."""
        self.joint_state[0, :, 0] = (np.asarray(joint_positions) - self.nominal) / 4.6
        self.joint_state[0, :, 1] = np.asarray(joint_velocities) / 35.0
        self.joint_state[0, :, 2] = self.last_action / 10.0
        self.general_state[0, 0:3] = np.clip(np.asarray(base_angular_velocity) / 50.0, -1.0, 1.0)
        self.general_state[0, 3:6] = velocity_command
        self.general_state[0, 6:9] = projected_gravity

        action = self._session.run(
            [OUTPUT_NAME],
            {
                "dynamic_joint_description": self.description,
                "dynamic_joint_state": self.joint_state,
                "general_state": self.general_state,
            },
        )[0][0]
        if action.shape != self.last_action.shape or not np.isfinite(action).all():
            raise ValueError(f"URMA output must be {self.last_action.size} finite values, got {action}")
        self.last_action = action.astype(np.float32)
        return self.nominal + self.action_scale * action
