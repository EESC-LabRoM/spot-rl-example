"""End-effector kinematics for the whole-body policy's EE observation block (policy.yaml v3).

The task frame is gravity-aligned and yaw-only (arXiv 2507.08656 3.2). Its horizontal origin
follows the torso; its vertical origin is the ground under the base plus the commanded body
height, so torso bob does not move the EE observation. Position tracks the arm_link_fngr origin,
orientation and angular velocity track arm_link_wr1, so jaw motion is not an EE rotation.

Everything here is analytic: the arm chain in spot_with_arm.urdf is seven revolute joints with
identity rotation origins, so forward kinematics and the geometric Jacobian are a short loop.
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from rl_deploy.spot.constants import ORDERED_JOINT_NAMES_SPOT_ARM

URDF_PATH = os.path.join(Path(__file__).resolve().parent.parent, "spot_with_arm.urdf")
# The link whose origin the policy tracks; `ee_command.reference_frame_origin` in policy.yaml.
EE_LINK = "arm_link_fngr"


def _parse_arm_chain(urdf_path=URDF_PATH):
    """Origins and axes of the seven arm joints, body -> arm_link_fngr, in parent-link frames."""
    root = ET.parse(urdf_path).getroot()
    joints = {}
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        axis = joint.find("axis")
        rpy = [float(value) for value in (origin.get("rpy", "0 0 0").split() if origin is not None else [0, 0, 0])]
        if any(abs(value) > 1e-12 for value in rpy):
            # A rotated joint origin would need a fixed rotation per link; the arm has none.
            continue
        joints[joint.get("name")] = (
            np.array([float(v) for v in (origin.get("xyz", "0 0 0").split() if origin is not None else [0, 0, 0])]),
            np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else None,
            joint.find("parent").get("link"),
            joint.find("child").get("link"),
        )
    chain = []
    expected_parent = "body"
    for name in ORDERED_JOINT_NAMES_SPOT_ARM:
        if name not in joints:
            raise ValueError(f"arm joint {name} is missing a usable URDF origin")
        offset, axis, parent, child = joints[name]
        if axis is None:
            raise ValueError(f"arm joint {name} has no axis")
        if parent != expected_parent:
            raise ValueError(f"arm joint {name} expected parent {expected_parent}, found {parent}")
        chain.append((name, offset, axis / np.linalg.norm(axis)))
        expected_parent = child
    if expected_parent != EE_LINK:
        raise ValueError(f"URDF arm chain ends at {expected_parent}, not {EE_LINK}")
    return chain


ARM_CHAIN = _parse_arm_chain()


def _axis_rotation(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues); the arm axes are exactly x, y or z."""
    cos, sin = np.cos(angle), np.sin(angle)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) * cos + sin * skew + (1.0 - cos) * np.outer(axis, axis)


def quat_to_matrix(quat_xyzw):
    """Rotation matrix of an xyzw quaternion."""
    x, y, z, w = quat_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(matrix):
    """xyzw quaternion of a rotation matrix, via the numerically stable largest-component branch."""
    trace = matrix.trace()
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (matrix[2, 1] - matrix[1, 2]) / s
        y = (matrix[0, 2] - matrix[2, 0]) / s
        z = (matrix[1, 0] - matrix[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(matrix[i, i] - matrix[j, j] - matrix[k, k] + 1.0) * 2.0
        components = [0.0, 0.0, 0.0]
        components[i] = 0.25 * s
        components[j] = (matrix[j, i] + matrix[i, j]) / s
        components[k] = (matrix[k, i] + matrix[i, k]) / s
        x, y, z = components
        w = (matrix[k, j] - matrix[j, k]) / s
    quat = np.array([x, y, z, w])
    return quat / np.linalg.norm(quat)


def quat_multiply(a, b):
    """xyzw quaternion product."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_conjugate(quat_xyzw):
    x, y, z, w = quat_xyzw
    return np.array([-x, -y, -z, w])


def slerp(a, b, alpha):
    """Shortest-arc quaternion slerp, matching faster.loco.locomanip.commands._slerp."""
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
    theta = np.arccos(min(abs(dot), 1.0 - 1e-7))
    if theta < 1e-4:
        out = a + alpha * (b - a)
    else:
        out = (np.sin((1.0 - alpha) * theta) * a + np.sin(alpha * theta) * b) / np.sin(theta)
    return out / max(float(np.linalg.norm(out)), 1e-9)


def rotation_vector(quat_xyzw):
    """Axis-angle of an xyzw quaternion, shortest arc."""
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    if quat[3] < 0.0:
        quat = -quat
    norm = float(np.linalg.norm(quat[:3]))
    if norm < 1e-12:
        return np.zeros(3)
    return quat[:3] * (2.0 * np.arctan2(norm, quat[3]) / norm)


def quat_error(target, current):
    """Rotation taking `current` to `target`, both xyzw."""
    return quat_multiply(target, quat_conjugate(current))


def orientation_columns(quat_xyzw):
    """The 6-vector the policy sees: the frame's own x and y axes in the observing frame.

    Training builds this as `_rotate_inv(conj(q), x)` and `_rotate_inv(conj(q), y)`, i.e. the first
    two columns of the rotation matrix.
    """
    matrix = quat_to_matrix(quat_xyzw)
    return np.concatenate([matrix[:, 0], matrix[:, 1]])


def yaw_quaternion(base_quat_xyzw):
    """The yaw-only part of the base orientation, matching `_update_ee_state`."""
    x, y, z, w = base_quat_xyzw
    half_yaw = 0.5 * np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([0.0, 0.0, np.sin(half_yaw), np.cos(half_yaw)])


class ArmKinematics:
    """Forward kinematics and the geometric Jacobian of the gripper, in the body frame."""

    def __init__(self, chain=ARM_CHAIN):
        self.chain = chain

    def body_frame_pose(self, arm_joint_positions):
        """arm_link_fngr position, arm_link_wr1 xyzw orientation and per-joint frames, torso frame."""
        position = np.zeros(3)
        rotation = np.eye(3)
        axes, origins = [], []
        for (_name, offset, axis), angle in zip(self.chain, arm_joint_positions):
            position = position + rotation @ offset
            axes.append(rotation @ axis)
            origins.append(position.copy())
            wrist = rotation
            rotation = rotation @ _axis_rotation(axis, float(angle))
        return position, matrix_to_quat(wrist), np.array(axes), np.array(origins)

    def jacobian(self, arm_joint_positions):
        """Linear Jacobian of the fngr origin and angular Jacobian of wr1, torso frame."""
        position, _quat, axes, origins = self.body_frame_pose(arm_joint_positions)
        linear = np.cross(axes, position - origins)
        angular = axes.copy()
        angular[-1] = 0.0
        return linear.T, angular.T

    def observation(
        self, joint_positions, joint_velocities, base_quat_xyzw, base_angular_velocity_body,
        base_height, base_linear_velocity_world, height_command,
    ):
        """The five measured EE observation terms in the policy's task frame.

        arguments
        joint_positions -- 19 measured joint positions, Spot order
        joint_velocities -- 19 measured joint velocities, Spot order
        base_quat_xyzw -- odom_tform_body rotation, xyzw
        base_angular_velocity_body -- base angular velocity rotated into the body frame
        base_height -- body origin height above the ground under it
        base_linear_velocity_world -- body origin velocity, odom frame
        height_command -- the commanded body height the policy receives
        """
        arm_q = np.asarray(joint_positions, dtype=np.float64)[12:]
        arm_qd = np.asarray(joint_velocities, dtype=np.float64)[12:]
        base_quat = np.asarray(base_quat_xyzw, dtype=np.float64)
        position_b, quat_b, _axes, _origins = self.body_frame_pose(arm_q)
        linear_jac, angular_jac = self.jacobian(arm_q)

        rotation_body = quat_to_matrix(base_quat)
        yaw_quat = yaw_quaternion(base_quat)
        rotation_yaw = quat_to_matrix(yaw_quat)
        omega_world = rotation_body @ np.asarray(base_angular_velocity_body, dtype=np.float64)
        yaw_rate_world = np.array([0.0, 0.0, omega_world[2]])
        offset_world = rotation_body @ position_b
        arm_linear_world = rotation_body @ (linear_jac @ arm_qd)
        relative_linear = np.cross(omega_world - yaw_rate_world, offset_world) + arm_linear_world
        relative_angular = omega_world - yaw_rate_world + rotation_body @ (angular_jac @ arm_qd)
        vertical_velocity = (
            np.asarray(base_linear_velocity_world, dtype=np.float64)
            + np.cross(omega_world, offset_world) + arm_linear_world
        )[2]

        position = rotation_yaw.T @ offset_world
        position[2] = float(base_height) + offset_world[2] - float(height_command)
        linear = rotation_yaw.T @ relative_linear
        linear[2] = vertical_velocity
        quat_ee_yaw = quat_multiply(quat_conjugate(yaw_quat), quat_multiply(base_quat, quat_b))
        return {
            "ee_position": position,
            "ee_quaternion": quat_ee_yaw,
            "ee_orientation": orientation_columns(quat_ee_yaw),
            "ee_linear_velocity": linear,
            "ee_angular_velocity": rotation_yaw.T @ relative_angular,
        }
