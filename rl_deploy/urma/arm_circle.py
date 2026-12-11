"""Operator-gated arm circle for locomotion-only policies.

URMA has no arm or end-effector input, so the arm is not the network's: Spot's arm PD tracks a
joint trajectory and the legs feel it as a disturbance. The trajectory traces the whole-body demo
circle (`ee_command.CIRCLE_*`) in the body frame, with arm_link_wr1 level and facing forward,
solved once by damped least squares on `ArmKinematics` and warm-started point to point.

The arm starts stowed. Releasing stow ramps the joints linearly to the first circle point and then
loops the circle; requesting stow ramps back. Every ramp starts from the last commanded target.
"""

import numpy as np

from rl_deploy.orbit.ee_command import CIRCLE_CENTER, CIRCLE_PERIOD_S, CIRCLE_RADIUS
from rl_deploy.orbit.ee_kinematics import ArmKinematics, quat_error, rotation_vector
from rl_deploy.spot.constants import JOINT_LIMITS, ORDERED_JOINT_NAMES_SPOT_ARM

# The folded arm, the same targets OnnxCommandGenerator holds for locomotion bundles.
ARM_STOW = (0.0, -3.1415, 3.1415, 1.5655, 0.0, -1.5655, 0.0)
# Elbow-up seed for the first circle point: the Isaac deploy sim's default arm pose.
IK_SEED = (0.0, -0.9, 1.8, 0.0, -0.9, 0.0, 0.0)
# arm_link_wr1 aligned with the body: the gripper level and pointing forward.
LEVEL_FORWARD_QUAT = np.array([0.0, 0.0, 0.0, 1.0])
RAMP_S = 3.0

_LOWER = np.array([JOINT_LIMITS[name]["lower"] for name in ORDERED_JOINT_NAMES_SPOT_ARM])
_UPPER = np.array([JOINT_LIMITS[name]["upper"] for name in ORDERED_JOINT_NAMES_SPOT_ARM])


def circle_points(step_dt):
    """Gripper positions for one period, the `EeCommand._circle_point` phase at each step."""
    steps = np.arange(int(round(CIRCLE_PERIOD_S / step_dt)))
    phase = 0.5 * np.pi + 2.0 * np.pi * steps * step_dt / CIRCLE_PERIOD_S
    offsets = np.stack([np.zeros_like(phase), np.cos(phase), np.sin(phase)], axis=1)
    return np.asarray(CIRCLE_CENTER) + CIRCLE_RADIUS * offsets


def solve_pose(kinematics, position, seed, iterations=300, damping=1e-2):
    """Six arm joints putting the gripper at `position` with wr1 level-forward; f1x keeps `seed`."""
    q = np.array(seed, dtype=np.float64)
    for _ in range(iterations):
        current, quat, _axes, _origins = kinematics.body_frame_pose(q)
        error = np.concatenate([
            position - current,
            rotation_vector(quat_error(LEVEL_FORWARD_QUAT, quat)),
        ])
        if np.linalg.norm(error) < 1e-9:
            break
        linear, angular = kinematics.jacobian(q)
        jacobian = np.vstack([linear, angular])[:, :6]
        q[:6] += jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * np.eye(6), error
        )
        q = np.clip(q, _LOWER, _UPPER)
    return q, float(np.linalg.norm(error))


def circle_trajectory(step_dt, kinematics=None):
    """(N, 7) arm joint targets for one circle period; raises if any point is off the circle."""
    kinematics = kinematics or ArmKinematics()
    q = np.array(IK_SEED, dtype=np.float64)
    trajectory = []
    for point in circle_points(step_dt):
        q, error = solve_pose(kinematics, point, q)
        if error > 1e-4:
            raise ValueError(f"arm circle point {point} is unreachable (residual {error:.2e})")
        trajectory.append(q.copy())
    trajectory = np.array(trajectory)
    largest_step = np.abs(np.diff(trajectory, axis=0, append=trajectory[:1])).max()
    if largest_step > 0.05:
        raise ValueError(f"arm circle jumps {largest_step:.3f} rad between steps")
    return trajectory


class ArmCircle:
    """Stow / circle state machine, advanced once per control step."""

    def __init__(self, step_dt=0.02, ramp_s=RAMP_S):
        self.trajectory = circle_trajectory(step_dt)
        self.stow = np.array(ARM_STOW, dtype=np.float64)
        self.ramp_steps = max(ramp_s / step_dt, 1.0)
        self._state = None
        self._start = None
        self._target = None
        self._elapsed = 0.0
        self._index = 0

    def _begin(self, state, measured_arm):
        self._state = state
        self._start = self._target if self._target is not None else np.asarray(measured_arm, dtype=np.float64)
        self._elapsed = 0.0

    def _ramp(self, goal):
        self._elapsed += 1.0
        alpha = min(self._elapsed / self.ramp_steps, 1.0)
        return self._start + alpha * (goal - self._start), alpha >= 1.0

    def step(self, stow_requested, measured_arm):
        """The seven arm targets for this step."""
        if stow_requested:
            if self._state != "stow":
                self._begin("stow", measured_arm)
            target, _done = self._ramp(self.stow)
        else:
            if self._state not in ("to_circle", "circle"):
                self._begin("to_circle", measured_arm)
            if self._state == "to_circle":
                target, done = self._ramp(self.trajectory[0])
                if done:
                    self._state = "circle"
                    self._index = 1
            else:
                target = self.trajectory[self._index % len(self.trajectory)]
                self._index += 1
        self._target = np.array(target, dtype=np.float64)
        return self._target
