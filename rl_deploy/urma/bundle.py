"""URMA policy bundles: the embodiment-scaling-laws student policy, described as Spot.

URMA (arXiv 2505.05753) reads one 18-d description vector per joint plus a robot context, so a
single network drives any morphology. A bundle directory holds:

    urma.yaml               -- this deployment's contract (see rl_deploy/urma/README.md)
    <model>.onnx            -- exported by rl_deploy/urma/export_bundle.py
    spot_description.json   -- joint positions/axes, bbox and feet, from the paper's SAPIEN script

`describe` is a line-by-line port of `LocomotionEnv.get_name_to_description_vector` and
`LocomotionEnv._initialize_urma_observations` (embodiment-scaling-laws, locomotion_env.py).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from rl_deploy.spot.constants import ORDERED_JOINT_NAMES_SPOT_BASE

MANIFEST = "urma.yaml"
# The training environments step the policy at dt=0.005 * decimation=4.
CONTROL_PERIOD_S = 0.02
ARM_MODES = ("off", "circle")


@dataclass(frozen=True)
class UrmaBundle:
    directory: Path
    policy_file: Path
    manifest: dict
    # The twelve leg joints in Spot order; the network drives only these.
    joint_names: list
    nominal_joint_positions: np.ndarray
    action_scale: float
    leg_kp: float
    leg_kd: float
    control_period_s: float
    joint_description: np.ndarray
    general_context: np.ndarray


def is_urma_bundle(directory) -> bool:
    return (Path(directory) / MANIFEST).is_file()


def check_cli(wbc: bool, arm: str):
    """Reject CLI options a locomotion-only URMA bundle cannot honor, before touching a robot."""
    if wbc:
        raise ValueError("URMA bundles are locomotion-only: run without --wbc")
    if arm not in ARM_MODES:
        raise ValueError(f"URMA bundles accept --arm {' or '.join(ARM_MODES)}, got {arm!r}")


def describe(robot, joint_names, kp, kd, action_scale, joint_max_velocity, mass):
    """Per-joint description vectors (J, 18) and the static robot context (11,).

    arguments
    robot -- parsed spot_description.json (get_description_vector_sapien.py layout)
    joint_names -- joints the network drives, in command order
    kp, kd, action_scale -- the PD law the network is told about
    joint_max_velocity -- rad/s, the same for every joint (the training actuators are uniform)
    mass -- total articulation mass in kg
    """
    bbox_lower = np.array(robot["bbox"][0], dtype=np.float64)
    bbox_upper = np.array(robot["bbox"][1], dtype=np.float64)
    original_bbox_min_z = bbox_lower[2]
    bbox_upper[2] -= original_bbox_min_z
    bbox_lower[2] = 0.0
    robot_dimensions = np.abs(bbox_lower - bbox_upper)
    robot_bbox_center = (bbox_lower + bbox_upper) / 2

    gains_and_action_scaling_factor = np.array([kp, kd, action_scale]) / np.array([50.0, 1.0, 0.4]) - 1.0
    mass_term = mass / 85.0 - 1.0

    rows = []
    for joint_name in joint_names:
        info = robot["joint_info"][joint_name]
        relative_joint_position = np.array(info["position"], dtype=np.float64)
        relative_joint_position[2] -= original_bbox_min_z
        relative_joint_position -= robot_bbox_center
        relative_joint_position_normalized = (
            relative_joint_position - (bbox_lower - robot_bbox_center)
        ) / (robot_dimensions + 1e-8)
        lower, upper = info["range"]
        rows.append(np.concatenate([
            relative_joint_position_normalized / 0.5 - 1.0,
            np.array(info["axis"], dtype=np.float64),
            [
                info["init_qpos"] / 4.6,
                info["torque_limit"] / 500.0 - 1.0,
                joint_max_velocity / 17.5 - 1.0,
                lower / 4.6,
                upper / 4.6,
            ],
            gains_and_action_scaling_factor,
            [mass_term],
            robot_dimensions / 1.0 - 1.0,
        ]))

    # The training env sizes every foot by the first foot link it finds.
    foot_bbox = next(iter(robot["foot_info"].values()))["bbox"]
    foot_size = np.abs(np.array(foot_bbox[0]) - np.array(foot_bbox[1]))
    general_context = np.concatenate([
        gains_and_action_scaling_factor,
        [mass_term],
        robot_dimensions / 1.0 - 1.0,
        [len(joint_names) / 15.0 - 1.0],
        foot_size / 0.25 - 1.0,
    ])
    return np.array(rows, dtype=np.float32), general_context.astype(np.float32)


def load_bundle(directory) -> UrmaBundle:
    """Resolve and validate a URMA bundle before any robot or simulator starts."""
    directory = Path(directory).resolve()
    with open(directory / MANIFEST) as f:
        manifest = yaml.safe_load(f)

    policy_file = directory / manifest["model"]["file"]
    if not policy_file.is_file():
        raise FileNotFoundError(f"URMA bundle is missing its model {policy_file}")

    control = manifest["control"]
    period = float(control["period_s"])
    if period != CONTROL_PERIOD_S:
        raise ValueError(f"URMA policies run at {CONTROL_PERIOD_S} s, manifest says {period} s")

    description = manifest["description"]
    with open(directory / description["file"]) as f:
        robot = json.load(f)
    joint_names = list(ORDERED_JOINT_NAMES_SPOT_BASE)
    missing = [name for name in joint_names if name not in robot["joint_info"]]
    if missing:
        raise ValueError(f"{description['file']} does not describe joints {missing}")

    action_scale = float(control["action_scale"])
    joint_description, general_context = describe(
        robot,
        joint_names,
        kp=float(description["kp"]),
        kd=float(description["kd"]),
        action_scale=action_scale,
        joint_max_velocity=float(description["joint_max_velocity"]),
        mass=float(description["mass_kg"]),
    )
    return UrmaBundle(
        directory=directory,
        policy_file=policy_file,
        manifest=manifest,
        joint_names=joint_names,
        nominal_joint_positions=np.array(
            [robot["joint_info"][name]["init_qpos"] for name in joint_names], dtype=np.float64
        ),
        action_scale=action_scale,
        leg_kp=float(control["leg_kp"]),
        leg_kd=float(control["leg_kd"]),
        control_period_s=period,
        joint_description=joint_description,
        general_context=general_context,
    )
