"""Build a URMA deployment bundle from an embodiment-scaling-laws student checkpoint.

    uv run python -m rl_deploy.urma.export_bundle \
        --checkpoint .../quadruped-3head/Gendog_v7_scaling_factor_1.000_.../....pt \
        --esl_repo /path/to/embodiment-scaling-laws \
        --out exported/urma-quadruped-sf1.0

Writes the ONNX model, a copy of spot_description.json and urma.yaml, then checks onnxruntime
against the torch policy on random inputs and on Spot's own description.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from rl_deploy.urma.bundle import CONTROL_PERIOD_S, MANIFEST, load_bundle
from rl_deploy.urma.policy import INPUT_NAMES, OUTPUT_NAME

DESCRIPTION = Path(__file__).resolve().parent / "spot_description.json"
# Sum of the link masses in rl_deploy/spot/spot_with_arm.urdf, the body the Isaac deploy sim loads.
SPOT_MASS_KG = 39.0674
# Leg PD on Spot: the stiffness/damping of the Isaac deploy sim (isaaclab_spot/isaac_model.py), so
# simulation and robot run the same law.
LEG_KP = 60.0
LEG_KD = 1.5
# The network is told the true leg gains: in Isaac, the all-robot model described with 60/1.5 is
# the only variant that stays upright on Spot; described as a GenBot dog (kp 20, kd 0.5) it falls.
DESCRIBED_KP = LEG_KP
DESCRIBED_KD = LEG_KD
ACTION_SCALE = 0.3
JOINT_MAX_VELOCITY = 30.0


def manifest(model_file, checkpoint):
    return {
        "model": {"file": model_file, "checkpoint": checkpoint},
        "control": {
            "period_s": CONTROL_PERIOD_S,
            "action_scale": ACTION_SCALE,
            "leg_kp": LEG_KP,
            "leg_kd": LEG_KD,
        },
        "description": {
            "file": DESCRIPTION.name,
            "kp": DESCRIBED_KP,
            "kd": DESCRIBED_KD,
            # spot_with_arm.urdf lists 100 rad/s, a placeholder; this is the training value.
            "joint_max_velocity": JOINT_MAX_VELOCITY,
            "mass_kg": SPOT_MASS_KG,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--esl_repo", type=Path, required=True, help="embodiment-scaling-laws checkout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.esl_repo / "scripts" / "distillation"))
    from urma_model.policy_3head_scale2 import get_policy

    policy = get_policy("cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    model_file = f"{args.checkpoint.stem}.onnx"
    joint_axes = {0: "batch", 1: "joints"}
    torch.onnx.export(
        policy,
        (torch.zeros(1, 12, 18), torch.zeros(1, 12, 3), torch.zeros(1, 20)),
        args.out / model_file,
        export_params=True,
        opset_version=17,
        dynamo=False,
        input_names=list(INPUT_NAMES),
        output_names=[OUTPUT_NAME],
        dynamic_axes={
            "dynamic_joint_description": joint_axes,
            "dynamic_joint_state": joint_axes,
            "general_state": {0: "batch"},
            OUTPUT_NAME: joint_axes,
        },
    )
    shutil.copyfile(DESCRIPTION, args.out / DESCRIPTION.name)
    with open(args.out / MANIFEST, "w") as f:
        # <family>/<run>/<run>.pt inside the Drive release, independent of where it was unpacked.
        release_path = "/".join(args.checkpoint.resolve().parts[-3:])
        yaml.safe_dump(manifest(model_file, release_path), f, sort_keys=False)

    bundle = load_bundle(args.out)
    session = ort.InferenceSession(str(bundle.policy_file), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    cases = [
        (rng.normal(size=(4, 12, 18)), rng.normal(size=(4, 12, 3)), rng.normal(size=(4, 20)))
        for _ in range(8)
    ]
    general = np.zeros((1, 20))
    general[0, 9:] = bundle.general_context
    cases.append((bundle.joint_description[None], rng.normal(scale=0.1, size=(1, 12, 3)), general))
    worst = 0.0
    for description, joint_state, general_state in cases:
        feeds = dict(zip(INPUT_NAMES, (x.astype(np.float32) for x in (description, joint_state, general_state))))
        with torch.no_grad():
            expected = policy(*(torch.from_numpy(x) for x in feeds.values())).numpy()
        worst = max(worst, float(np.abs(session.run([OUTPUT_NAME], feeds)[0] - expected).max()))
    if worst > 1e-3:
        raise RuntimeError(f"ONNX diverges from torch by {worst:.2e}")
    print(f"Wrote {args.out} (epoch {checkpoint.get('epoch')}); onnxruntime vs torch max |diff| {worst:.2e}")


if __name__ == "__main__":
    main()
