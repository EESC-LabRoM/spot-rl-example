# URMA (embodiment scaling laws) on Spot

Runs the URMA student policies from [BoAi01/embodiment-scaling-laws](https://github.com/BoAi01/embodiment-scaling-laws)
(arXiv 2505.05753, Drive release `1t34WnWqBX_wjdaSHAIZ4-UM9TJNrLG1s`) through the normal deploy
entry points. URMA reads one description vector per joint, so Spot is just another embodiment;
the network drives the 12 leg joints. The policy has no arm input: the arm is PD-tracked by
Spot and acts as a disturbance.

```bash
uv run rl_deploy/spot_rl_isaac.py --policy_dir exported/urma-allrobot-sf1.0                # stowed arm
uv run rl_deploy/spot_rl_isaac.py --policy_dir exported/urma-allrobot-sf1.0 --arm circle   # z toggles circle
uv run rl_deploy/spot_rl_demo.py ROBOT_IP --policy_dir exported/urma-allrobot-sf1.0 [--arm circle]
```

- A `--policy_dir` containing `urma.yaml` selects this path. `--wbc` and `--arm easy/full` are
  rejected; `--arm circle` is rejected for non-URMA bundles.
- `--arm circle` starts stowed. `z` ramps the arm (3 s, joint space) to the whole-body demo circle,
  12 cm radius, 8 s period, centred 0.67 m ahead and 0.23 m up in the body frame, gripper level.
  Press `z` again to ramp back to stow. WASD/QE drive the legs as usual.
- Leg PD sent to Spot is 60 / 1.5, the same as the Isaac deploy sim actuators. The arm uses the same gains
  as the existing locomotion path.

## Bundle

| file | content |
|---|---|
| `urma.yaml` | model file, control (`action_scale`, `leg_kp`, `leg_kd`, 0.02 s), what the network is told (`description`: kp, kd, joint max velocity, mass) |
| `*.onnx` | inputs `dynamic_joint_description [B,J,18]`, `dynamic_joint_state [B,J,3]`, `general_state [B,20]` -> `actions [B,J]` |
| `spot_description.json` | joint positions/axes/limits/nominal pose, bbox and feet of `rl_deploy/spot/spot_with_arm.urdf` (arm stowed) |

`policy.py` holds the observation/action contract (a port of `LocomotionEnv._get_observations` and
`one_policy_observation_to_inputs`); `bundle.py:describe` ports `get_name_to_description_vector`.

Build a bundle from any checkpoint of the release:

```bash
uv run python -m rl_deploy.urma.export_bundle --checkpoint <release>/<family>/<run>/<run>.pt \
    --esl_repo /path/to/embodiment-scaling-laws --out exported/urma-<name>
```

`spot_description.json` came from the paper's `generation/get_description_vector_sapien.py`
(SAPIEN 2.2.2, numpy 1.23, renderer lines removed). The nominal pose is the GenBot dogs':
hx ±0.1, hy 0.8 front / 1.0 rear, kn -1.5. The same script reproduces the published Go2 joint
positions and axes exactly.

## Status (Isaac, 2026-12-10)

- The pipeline is validated on a training robot: GenBot `gendog_8` (URDF from the repo, kp 20/0.5,
  23.5 Nm) stands and tracks 0.5 m/s forward, 0.4 m/s lateral, 0.6 rad/s yaw and -0.4 m/s with both
  the quadruped and the all-robot sf1.0 models, tilt < 4°.
- Spot is out of distribution (39 kg, 1.2 m, 45/115 Nm against Go2-sized dogs):
  - quadruped sf1.0: falls immediately for both description gains;
  - all-robot sf1.0, described 20/0.5: falls in 0.9 s;
  - **all-robot sf1.0, described 60/1.5 (the `urma-allrobot-sf1.0` bundle): stays upright through the
    stand / walk / circle / walk+circle sequence but crouches at 0.29 m body height and does not
    walk** (body velocity ≈ 0 for a 0.5 m/s command).
- Zero action (hold nominal at kp 60) sags to 0.34 m. The arm circle tips it over after ~11 s.
