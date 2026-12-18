# Policy drop-in directory

Both deployment scripts use this directory when no policy option is passed:

```bash
uv run rl_deploy/spot_rl_isaac.py
uv run rl_deploy/spot_rl_demo.py ROBOT_IP
```

Before running either command, place exactly these two files here:

```text
rl_deploy/configs/
├── <run-name>.onnx
├── policy.yaml
├── env.yaml
└── agent.yaml
```

- Keep exactly one `.onnx` file.
- The ONNX and `policy.yaml` must come from the same Faster `exported/` directory.
- Keep this repository's `env.yaml`; it contains deployment-specific Spot and simulator settings.
- `agent.yaml` is retained metadata and is not read by deployment.

Faster uploads the ONNX and `policy.yaml` together in the run's model artifact, so a deployment
machine does not need the Faster checkout or local run directory. Download both artifact files,
replace the old ONNX and manifest here, and run without `--policy_dir`.

To use a bundle elsewhere without copying it here:

```bash
uv run rl_deploy/spot_rl_isaac.py --policy_dir /path/to/exported
uv run rl_deploy/spot_rl_demo.py ROBOT_IP --policy_dir /path/to/exported
```

## Whole-body bundles

A bundle whose `policy.yaml` declares an `ee_command` block is a whole-body policy: the network
drives the seven arm joints against an end-effector command. It needs `--wbc`, and a locomotion
bundle must not be run with it -- either mismatch is rejected before the robot is touched.

```bash
uv run rl_deploy/spot_rl_isaac.py --policy_dir /path/to/exported --wbc
uv run rl_deploy/spot_rl_demo.py ROBOT_IP --policy_dir /path/to/exported --wbc
```

- `--wbc_start stow` (default) keeps the arm folded until the operator presses `z`; `z` again ramps
  it back to stow over the manifest's `arm_step.stow_mode.ramp_s`. Use `--wbc_start policy` to hand
  the arm to the network immediately, which is what an unattended sim demo wants.
- `--ee_goals poses` (default) replays the bundle's own reachability goal table, the same poses the
  policy was trained against. `--ee_goals circle` traces a 12 cm vertical circle 0.67 m ahead
  every 8 s, the command the Faster demo videos use.
- `--wbc` drives the arm itself, so it cannot be combined with `--arm easy/full`.
- Whole-body bundles are `contract_version: 3`. The gripper position (`arm_link_fngr`),
  orientation (`arm_link_wr1`), velocities and the look-ahead twist are computed from the measured
  state by `rl_deploy/orbit/ee_kinematics.py` and `ee_command.py`. The task frame is gravity-aligned,
  yaw-only, with its vertical origin at the ground plus the commanded body height.
  `rl_deploy/orbit/testdata/ee_kinematics_fixture.json` pins that math against trot and crawl
  rollouts of the training simulator.
- On Spot, start `--wbc` standing on level ground. Deploy samples Spot's ground-plane
  estimate before joint streaming and holds that floor reference for the run. If the
  estimate is missing, tilted, or unstable, joint streaming does not start.
