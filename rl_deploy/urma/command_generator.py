"""Spot command stream for URMA policies, the counterpart of OnnxCommandGenerator.

The network drives the twelve leg joints (see `rl_deploy/urma/policy.py` for the observation and
action contract). The arm holds stow or follows `ArmCircle`; the network never sees it except
through the description's mass and bounding box.
"""

import time

import numpy as np
from bosdyn.api import robot_command_pb2
from bosdyn.util import seconds_to_timestamp, set_timestamp_from_now, timestamp_to_sec

import rl_deploy.orbit.observations as ob
from rl_deploy.spot.constants import (
    DEFAULT_K_Q_P,
    DEFAULT_K_QD_P,
    JOINT_LIMITS,
    ORDERED_JOINT_NAMES_SPOT,
)
from rl_deploy.urma.arm_circle import ARM_STOW, ArmCircle
from rl_deploy.urma.bundle import UrmaBundle, check_cli
from rl_deploy.urma.policy import UrmaPolicy


class UrmaCommandGenerator:
    def __init__(self, context, bundle: UrmaBundle, verbose=False, logger=None, arm="off"):
        check_cli(False, arm)
        self._context = context
        self.verbose = verbose
        self.logger = logger
        self._policy = UrmaPolicy(
            bundle.policy_file,
            bundle.joint_description,
            bundle.general_context,
            bundle.nominal_joint_positions,
            bundle.action_scale,
        )
        joints = len(bundle.joint_names)
        self._legs = joints
        self._lower = np.array([JOINT_LIMITS[name]["lower"] for name in ORDERED_JOINT_NAMES_SPOT])
        self._upper = np.array([JOINT_LIMITS[name]["upper"] for name in ORDERED_JOINT_NAMES_SPOT])
        dof = len(ORDERED_JOINT_NAMES_SPOT)
        self._kp = [bundle.leg_kp] * joints + list(DEFAULT_K_Q_P[joints:dof])
        self._kd = [bundle.leg_kd] * joints + list(DEFAULT_K_QD_P[joints:dof])

        self._arm_circle = ArmCircle(bundle.control_period_s) if arm == "circle" else None
        # The arm starts folded; the operator's stow key releases it to the circle.
        self._context.stow_mode = True
        self._count = 1

        print(
            f"[urma] model={bundle.policy_file.name} joints={joints} "
            f"action_scale={bundle.action_scale} leg_kp={bundle.leg_kp} leg_kd={bundle.leg_kd} "
            f"arm={arm}"
        )

    def __call__(self):
        """Run the policy on the latest state; return the JointControlStreamRequest to send."""
        t_start_call = time.perf_counter()
        timing = getattr(self._context, "timing_dict", None)
        if timing is not None:
            dt_total_step = t_start_call - timing.get("last_call_time", t_start_call)
            timing["last_call_time"] = t_start_call
            dt_divider_to_onnx = t_start_call - timing.get("divider_end", t_start_call)
            dt_state_arrival_to_compute = t_start_call - timing.get("state_arrival", t_start_call)
            dt_divider_wait = timing.get("dt_divider_wait", 0.0)
        else:
            dt_total_step = dt_divider_to_onnx = dt_state_arrival_to_compute = dt_divider_wait = 0.0

        state = self._context.latest_state
        positions = np.asarray(state.joint_states.position, dtype=np.float64)
        velocities = np.asarray(state.joint_states.velocity, dtype=np.float64)
        angular_velocity = np.asarray(ob.get_base_angular_velocity(state), dtype=np.float64)
        gravity = np.asarray(ob.get_projected_gravity(state), dtype=np.float64)
        command = np.asarray(self._context.velocity_cmd, dtype=np.float64)
        previous_action = self._policy.last_action / 10.0

        t_onnx_start = time.perf_counter()
        legs = self._policy(
            positions[:self._legs], velocities[:self._legs], angular_velocity, gravity, command
        )
        t_onnx_end = time.perf_counter()
        if self.verbose:
            print(
                "[urma] joint_state", self._policy.joint_state[0].tolist(),
                "general", self._policy.general_state[0].tolist(),
            )

        arm = (
            np.array(ARM_STOW)
            if self._arm_circle is None
            else self._arm_circle.step(bool(self._context.stow_mode), positions[self._legs:])
        )
        targets = np.clip(np.concatenate([legs, arm]), self._lower, self._upper).tolist()
        proto = self.create_proto(targets)
        t_post_end = time.perf_counter()

        if self.logger is not None:
            joint_state = self._policy.joint_state[0]
            self.logger.log_state(
                raw_base_linear_velocity=ob.get_base_linear_velocity(state),
                raw_base_angular_velocity=angular_velocity,
                raw_projected_gravity=gravity,
                raw_joint_positions=list(positions),
                raw_joint_velocities=list(velocities),
                raw_joint_loads=ob.get_join_load(state),
                response_timestamp=ob.get_response_timestamp(state),
                spot_current_positions=list(positions),
                spot_current_velocities=list(velocities),
                # URMA reads no linear velocity; the slot keeps the raw body-frame value.
                preprocessed_base_linear_velocity=ob.get_base_linear_velocity(state),
                preprocessed_base_angular_velocity=self._policy.general_state[0, 0:3].copy(),
                preprocessed_projected_gravity=gravity,
                preprocessed_velocity_cmd=command,
                preprocessed_joint_positions=joint_state[:, 0].copy(),
                preprocessed_joint_velocities=joint_state[:, 1].copy(),
                preprocessed_last_action=previous_action,
                commanded_action=targets,
                dt_divider_wait=dt_divider_wait,
                dt_divider_to_onnx=dt_divider_to_onnx,
                dt_onnx_compute=t_onnx_end - t_onnx_start,
                dt_post_process=t_post_end - t_onnx_end,
                dt_total_step=dt_total_step,
                dt_state_arrival_to_compute=dt_state_arrival_to_compute,
                raw_state_proto_bytes=state.SerializeToString(),
                proto_bytes=proto.SerializeToString(),
                command_user_key=proto.joint_command.user_command_key,
                command_request_timestamp=timestamp_to_sec(proto.header.request_timestamp),
                command_end_time=timestamp_to_sec(proto.joint_command.end_time),
            )

        self._count += 1
        self._context.count += 1
        return proto

    def create_proto(self, pos_command):
        """JointControlStreamRequest for `pos_command` (Spot order), as OnnxCommandGenerator sends it."""
        update_proto = robot_command_pb2.JointControlStreamRequest()
        set_timestamp_from_now(update_proto.header.request_timestamp)
        update_proto.header.client_name = "rl_example_client"

        # Fill in gains the first dt; the robot keeps them afterwards.
        if self._count <= 3:
            update_proto.joint_command.gains.k_q_p.extend(self._kp)
            update_proto.joint_command.gains.k_qd_p.extend(self._kd)

        update_proto.joint_command.position.extend(pos_command)
        update_proto.joint_command.velocity.extend([0.0] * len(pos_command))
        update_proto.joint_command.load.extend([0.0] * len(pos_command))

        observation_time = self._context.latest_state.joint_states.acquisition_timestamp
        end_time = seconds_to_timestamp(timestamp_to_sec(observation_time) + 0.1)
        update_proto.joint_command.end_time.CopyFrom(end_time)
        # Let it extrapolate the command a little
        update_proto.joint_command.extrapolation_duration.nanos = int(5 * 1e6)
        # Set user key for latency tracking
        update_proto.joint_command.user_command_key = self._count
        return update_proto
