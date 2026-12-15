"""Drive the whole-body policy's end-effector command, exactly as training did (policy.yaml v3).

Port of `faster.loco.locomanip.commands.LocomanipCommands` for a single robot: draw a goal pose,
interpolate a waypoint towards it (lerp in position, slerp in orientation) at a sampled speed, hold,
then resample from wherever the gripper actually is. The commanded twist closes the gap from the
*measured* gripper pose to the waypoint `lead_s` ahead, over `lead_s`, clipped. Training samples
`lead_s` per trajectory from `lead_range_s`; deployment uses the middle of that range.

`circle` replaces the goal table with a vertical circle in front of the robot, the same command the
training simulator was checked against for the demo videos: the goal is the moving waypoint and the
orientation is held at the table's front-facing pose.
"""

import random

import numpy as np

from rl_deploy.orbit.ee_kinematics import (
    orientation_columns,
    quat_error,
    rotation_vector,
    slerp,
)

CIRCLE_CENTER = (0.67, 0.0, 0.23)
CIRCLE_RADIUS = 0.12
CIRCLE_PERIOD_S = 8.0
CIRCLE_POSE_INDEX = 56
CONTRACT = {
    "frame": "gravity_aligned_yaw",
    "reference_frame_origin": "arm_link_fngr",
    "orientation_frame": "arm_link_wr1",
    "z_origin": "terrain_below_base_plus_height_command",
}


class EeCommand:
    """The EE trajectory clock, goal table and twist command for one robot."""

    def __init__(self, goal_poses, speed_range, hold_range_s, twist_clip, lead_range_s,
            step_dt=0.02, seed=0, circle=False):
        self.positions = np.array([pose["position"] for pose in goal_poses], dtype=np.float64)
        self.quaternions = np.array([pose["quaternion"] for pose in goal_poses], dtype=np.float64)
        self.quaternions /= np.linalg.norm(self.quaternions, axis=1, keepdims=True)
        self.pose_ids = [int(pose["index"]) for pose in goal_poses]
        self.stow_rows = [i for i, pose_id in enumerate(self.pose_ids) if pose_id == -1]
        self.active_rows = [i for i, pose_id in enumerate(self.pose_ids) if pose_id != -1]
        self.speed_range = tuple(float(value) for value in speed_range)
        self.hold_range = tuple(float(value) for value in hold_range_s)
        self.twist_clip = tuple(float(value) for value in twist_clip)
        self.lead_s = 0.5 * (float(lead_range_s[0]) + float(lead_range_s[1]))
        self.step_dt = float(step_dt)
        self.circle = circle
        self.circle_quat = self.quaternions[
            self.pose_ids.index(CIRCLE_POSE_INDEX) if CIRCLE_POSE_INDEX in self.pose_ids else 0
        ].copy()
        self.rng = random.Random(seed)
        self.row = 0
        self.start_pos = np.zeros(3)
        self.start_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.goal_pos = np.zeros(3)
        self.goal_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.target_pos = np.zeros(3)
        self.target_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.traj_steps = 1.0
        self.hold_steps = 0.0
        self.elapsed = 0.0
        self.alpha = 0.0
        self._pending_reset = True
        self._stowed = False
        self._circle_approach = False

    @classmethod
    def from_manifest(cls, manifest, mode="poses", step_dt=0.02, seed=0):
        """Build the command the bundle asks for; `circle` swaps in the demo circle."""
        ee = (manifest or {}).get("ee_command")
        if not ee:
            raise ValueError(
                "--wbc requested but policy.yaml has no 'ee_command' block: this policy is not a "
                "whole-body policy"
            )
        for key, value in CONTRACT.items():
            if ee.get(key) != value:
                raise ValueError(
                    f"policy.yaml ee_command.{key} is {ee.get(key)!r}, deployment implements "
                    f"{value!r}; re-export the bundle"
                )
        for key in ("speed_range", "hold_range_s", "twist_clip", "lead_range_s"):
            if key not in ee:
                raise ValueError(f"policy.yaml ee_command is missing {key}; re-export the bundle")
        if mode not in ("poses", "circle"):
            raise ValueError(f"Unknown EE goal mode: {mode}")
        if not ee.get("goal_poses"):
            raise ValueError("policy.yaml ee_command carries no goal_poses; re-export the bundle")
        print(f"[ee] goals={mode} count={len(ee['goal_poses'])} speed={ee['speed_range']} "
              f"hold={ee['hold_range_s']}s twist_clip={ee['twist_clip']} "
              f"lead={ee['lead_range_s']}s seed={seed}")
        return cls(ee["goal_poses"], ee["speed_range"], ee["hold_range_s"], ee["twist_clip"],
                   ee["lead_range_s"], step_dt=step_dt, seed=seed, circle=mode == "circle")

    def reset(self):
        """Redraw on the next step, anchored at wherever the gripper is then."""
        self._pending_reset = True
        self.elapsed = 0.0
        self.alpha = 0.0
        self._stowed = False
        self._circle_approach = False

    def _resample(self, measured_pos, measured_quat, stow=False, circle_entry=False):
        self.start_pos = np.array(measured_pos, dtype=np.float64)
        self.start_quat = np.array(measured_quat, dtype=np.float64)
        if circle_entry:
            self.goal_pos, self.goal_quat = self._circle_point(0.0), self.circle_quat
        else:
            self.row = self.stow_rows[0] if stow else self.rng.choice(self.active_rows)
            self.goal_pos = self.positions[self.row].copy()
            self.goal_quat = self.quaternions[self.row].copy()
        speed = self.rng.uniform(*self.speed_range)
        distance = float(np.linalg.norm(self.goal_pos - self.start_pos))
        self.traj_steps = max(distance / speed / self.step_dt, 1.0)
        self.hold_steps = self.rng.uniform(*self.hold_range) / self.step_dt
        self.target_pos = self.start_pos.copy()
        self.target_quat = self.start_quat.copy()
        self.elapsed = 0.0

    def _circle_point(self, steps):
        phase = 0.5 * np.pi + 2.0 * np.pi * steps * self.step_dt / CIRCLE_PERIOD_S
        center = np.asarray(CIRCLE_CENTER)
        return center + CIRCLE_RADIUS * np.array([0.0, np.cos(phase), np.sin(phase)])

    def step(self, measured_pos, measured_quat, stow=False):
        """Advance one control step against the measured gripper pose.

        return dict with ee_twist_commands, ee_goal_position and ee_goal_orientation
        """
        measured_pos = np.asarray(measured_pos, dtype=np.float64)
        measured_quat = np.asarray(measured_quat, dtype=np.float64)
        if self._pending_reset or stow != self._stowed:
            self._circle_approach = self.circle and self._stowed and not stow
            self._stowed = stow
            self._pending_reset = False
            if stow or not self.circle or self._circle_approach:
                self._resample(measured_pos, measured_quat, stow, self._circle_approach)
        if self._circle_approach and self.elapsed >= self.traj_steps:
            self._circle_approach = False
            self.elapsed = 0.0
        if self.circle and not stow and not self._circle_approach:
            self.elapsed += 1.0
            self.target_pos = self._circle_point(self.elapsed)
            self.target_quat = self.circle_quat
            self.goal_pos, self.goal_quat = self.target_pos, self.circle_quat
            lead_pos = self._circle_point(self.elapsed + self.lead_s / self.step_dt)
            lead_quat = self.circle_quat
        else:
            self.elapsed += 1.0
            if not stow and not self.circle and self.elapsed >= self.traj_steps + self.hold_steps:
                self._resample(measured_pos, measured_quat)
            self.alpha = min(self.elapsed / self.traj_steps, 1.0)
            lead = min((self.elapsed + self.lead_s / self.step_dt) / self.traj_steps, 1.0)
            self.target_pos = self.start_pos + self.alpha * (self.goal_pos - self.start_pos)
            self.target_quat = slerp(self.start_quat, self.goal_quat, self.alpha)
            lead_pos = self.start_pos + lead * (self.goal_pos - self.start_pos)
            lead_quat = slerp(self.start_quat, self.goal_quat, lead)

        linear_clip, angular_clip = self.twist_clip
        linear = np.clip((lead_pos - measured_pos) / self.lead_s, -linear_clip, linear_clip)
        angular = np.clip(
            rotation_vector(quat_error(lead_quat, measured_quat)) / self.lead_s,
            -angular_clip,
            angular_clip,
        )
        return {
            "ee_twist_commands": np.concatenate([linear, angular]),
            "ee_goal_position": self.goal_pos.copy(),
            "ee_goal_orientation": orientation_columns(self.goal_quat),
        }
