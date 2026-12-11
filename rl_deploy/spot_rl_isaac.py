import argparse
import os
import sys
from pathlib import Path

# Make the repository package importable when this file is launched directly.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Setting up a Spot Gripper environment.")
parser.add_argument(
    "--num_envs", type=int, default=1, help="Number of environments to spawn."
)
parser.add_argument(
    "--video", action="store_true", default=False, help="Record videos during training."
)
parser.add_argument(
    "--video_length",
    type=int,
    default=200,
    help="Length of the recorded video (in steps).",
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
configs_dir = Path(__file__).resolve().parent / "configs"

# Importable before Isaac Sim starts; keeps this CLI identical to spot_rl_demo.py.
from rl_deploy.orbit import arm_motion, orbit_configuration

orbit_configuration.add_policy_bundle_argument(parser, configs_dir)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)

parser.add_argument(
    "--hdf5_log",
    type=str,
    default="spot_isaac_sim.hdf5",
    help="Path to save HDF5 log of observations.",
)

# parse the arguments
args_cli = parser.parse_args()
# args_cli.experience = "isaacsim.exp.full.kit"  # Set the experience here

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import torch
from isaaclab.envs import ManagerBasedEnv
from utils.hdf5_logger import HDF5Logger

from rl_deploy.hid.terminal_keyboard import TerminalKeyboard
from rl_deploy.orbit.onnx_command_generator import (
    OnnxCommandGenerator,
    OnnxControllerContext,
    StateHandler,
)
from rl_deploy.isaaclab_spot.isaac_spot import IsaacMockSpot
from rl_deploy.isaaclab_spot.spot_env import SpotFlatEnvCfg
from rl_deploy.urma import bundle as urma_bundle
from rl_deploy.urma.command_generator import UrmaCommandGenerator


def main():
    """Main function."""
    urma = urma_bundle.is_urma_bundle(args_cli.policy_dir)
    if urma:
        urma_bundle.check_cli(args_cli.wbc, args_cli.arm)
        bundle = urma_bundle.load_bundle(args_cli.policy_dir)
    else:
        bundle = orbit_configuration.resolve_policy_bundle(
            args_cli.policy_dir, configs_dir
        )
        wbc = orbit_configuration.validate_wbc_selection(bundle, args_cli.wbc, args_cli.arm)
        arm = arm_motion.from_manifest(bundle.manifest, args_cli.arm)

    env_cfg = SpotFlatEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device

    # wrap for video recording
    env = ManagerBasedEnv(env_cfg)

    obs, _ = env.reset()
    logger = HDF5Logger(args_cli.hdf5_log)
    context = OnnxControllerContext()
    state_handler = StateHandler(context)
    if urma:
        command_generator = UrmaCommandGenerator(
            context, bundle, False, logger=logger, arm=args_cli.arm
        )
        stow = True if args_cli.arm == "circle" else None
    else:
        command_generator = OnnxCommandGenerator(
            context, bundle.config, bundle.policy_file, False, logger=logger, arm_motion=arm,
            wbc=wbc, ee_goals=args_cli.ee_goals, wbc_start=args_cli.wbc_start,
        )
        stow = (args_cli.wbc_start == "stow") if wbc else None
    gamepad = TerminalKeyboard(context, x_vel=0.0, y_vel=0.0, yaw=0.0, stow=stow)

    spot = IsaacMockSpot()

    # Start streams
    spot.start_state_stream(state_handler)

    obs_dict, _ = env.reset()
    spot.set_state(obs_dict["spot"])
    spot.start_command_stream(command_generator)
    # gamepad.start_listening()

    for i in range(20000):
        # run everything in inference mode
        with torch.inference_mode():
            actions = spot.command_update().to(env_cfg.sim.device)
            obs_dict, _ = env.step(actions)
            spot.set_state(obs_dict["spot"])
            # The logger object might not have logger.log so let's log safe
            if logger and hasattr(logger, "log"):
                logger.log(obs_dict)
        gamepad.listen_loop()

    # gamepad.stop_listening()

    # close the simulator
    env.close()
    logger.save()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
