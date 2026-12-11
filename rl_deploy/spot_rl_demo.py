# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

import argparse
import atexit
import signal
import sys
from math import cos, isfinite, radians
from pathlib import Path
from statistics import median
from time import sleep

import bosdyn.client.util
from bosdyn.client.frame_helpers import get_a_tform_b
from bosdyn.client.robot_state import RobotStateClient
import orbit.orbit_configuration
from rl_deploy.hid.terminal_keyboard import TerminalKeyboard
from rl_deploy.orbit import arm_motion
from rl_deploy.orbit.onnx_command_generator import (
    OnnxCommandGenerator,
    OnnxControllerContext,
    StateHandler,
)
from rl_deploy.spot.mock_spot import MockSpot
from rl_deploy.spot.spot import Spot
from rl_deploy.utils.event_divider import EventDivider
from rl_deploy.utils.hdf5_logger import HDF5Logger
from rl_deploy.urma import bundle as urma_bundle
from rl_deploy.urma.command_generator import UrmaCommandGenerator

from datetime import datetime


def _safe_save_hdf5(logger: HDF5Logger, reason: str):
    try:
        logger.save(reason=reason)
    except Exception as exc:
        print(f"Failed to save HDF5 log during {reason}: {exc!r}")


def _run_cleanup_step(description: str, cleanup_func):
    print(description)
    try:
        cleanup_func()
    except KeyboardInterrupt:
        print(f"Interrupted during {description}; continuing cleanup.")
    except Exception as exc:
        print(f"Failed during {description}: {exc!r}")


def _register_emergency_hdf5_saves(logger: HDF5Logger):
    def save_on_exit():
        _safe_save_hdf5(logger, "process exit")

    def save_on_signal(signum, frame):
        if logger.is_save_in_progress_on_current_thread():
            print(f"HDF5 save already in progress; ignoring signal {signum}.")
            return
        print(f"Received signal {signum}; saving during shutdown.")
        raise KeyboardInterrupt

    atexit.register(save_on_exit)
    signal.signal(signal.SIGINT, save_on_signal)
    signal.signal(signal.SIGTERM, save_on_signal)


def main():
    """Command line interface. change that is ok"""
    parser = argparse.ArgumentParser()
    bosdyn.client.util.add_base_arguments(parser)
    configs_dir = Path(__file__).resolve().parent / "configs"
    orbit.orbit_configuration.add_policy_bundle_argument(
        parser, configs_dir
    )
    parser.add_argument("-m", "--mock", action="store_true")
    parser.add_argument(
        "--hdf5_log",
        type=str,
        default=f"spot_isaac_real_{datetime.now().strftime('%Y%m%d_%H%M%S')}.hdf5",
        help="Path to save HDF5 log of observations.",
    )
    parser.add_argument(
        "--run_metadata",
        type=Path,
        default=None,
        help="Optional JSON sidecar with run metadata to store as HDF5 attributes.",
    )
    options = parser.parse_args()

    # Resolve the full runtime contract and instantiate ONNX before any robot
    # connection, lease, power-on, or command-stream operation.
    urma = urma_bundle.is_urma_bundle(options.policy_dir)
    wbc = False
    if urma:
        urma_bundle.check_cli(options.wbc, options.arm)
        bundle = urma_bundle.load_bundle(options.policy_dir)
        print("Loaded URMA bundle: ", bundle.directory)
        print("Loaded manifest: ", bundle.manifest)
        control_period_s = bundle.control_period_s
    else:
        bundle = orbit.orbit_configuration.resolve_policy_bundle(
            options.policy_dir, configs_dir
        )
        print("Loaded policy bundle: ", bundle.directory)
        print("Loaded configs: ", bundle.config)
        wbc = orbit.orbit_configuration.validate_wbc_selection(bundle, options.wbc, options.arm)
        arm = arm_motion.from_manifest(bundle.manifest, options.arm)
        control_period_s = bundle.config.control_period_s

    context = OnnxControllerContext()
    state_handler = StateHandler(context)
    print("Verbose option: ", options.verbose)

    metadata_path = options.run_metadata
    if metadata_path is None:
        default_metadata_path = Path(options.hdf5_log).with_suffix(".metadata.json")
        metadata_path = default_metadata_path if default_metadata_path.exists() else None

    logger = HDF5Logger(options.hdf5_log, metadata_path=metadata_path)
    _register_emergency_hdf5_saves(logger)
    if urma:
        command_generator = UrmaCommandGenerator(
            context, bundle, options.verbose, logger=logger, arm=options.arm
        )
        stow = True if options.arm == "circle" else None
    else:
        command_generator = OnnxCommandGenerator(
            context, bundle.config, bundle.policy_file, options.verbose, logger=logger,
            arm_motion=arm, wbc=wbc, ee_goals=options.ee_goals, wbc_start=options.wbc_start,
        )
        stow = (options.wbc_start == "stow") if wbc else None
    gamepad = TerminalKeyboard(context, stow=stow)
    timeing_policy = EventDivider(context, control_period_s)

    if options.mock:
        spot = MockSpot()
    else:
        print("Connecting Spot")
        spot = Spot(options)
        print("OK")

    with spot.lease_keep_alive():
        try:
            print("Powering on and standing")
            spot.power_on()
            spot.stand(0.0)
            if wbc and not options.mock:
                state_client = spot.robot.ensure_client(RobotStateClient.default_service_name)
                ground_samples = []
                min_up = cos(radians(5))
                for i in range(5):
                    if i:
                        sleep(0.05)
                    state = state_client.get_robot_state(timeout=2.0)
                    snapshot = state.kinematic_state.transforms_snapshot
                    ground = get_a_tform_b(snapshot, "odom", "gpe")
                    assert ground is not None, "Spot did not report the gpe ground frame"
                    assert isfinite(ground.z) and ground.rot.transform_point(0, 0, 1)[2] >= min_up, (
                        "Whole-body control requires a level floor"
                    )
                    ground_samples.append(ground.z)
                assert max(ground_samples) - min(ground_samples) <= 0.02, (
                    "Spot ground plane height is unstable"
                )
                context.ground_z = median(ground_samples)
                body_z = get_a_tform_b(snapshot, "odom", "body").z
                body_height = body_z - context.ground_z
                assert isfinite(body_height) and body_height > 0.0, (
                    "Spot body must be above the estimated ground plane"
                )
                print(
                    f"[ee] odom_z={body_z:.3f} floor_z={context.ground_z:.3f} "
                    f"body_height={body_height:.3f} m"
                )
            print("start state stream")
            spot.start_state_stream(state_handler)

            # input(" OK To enter loop")
            print("start command stream")
            spot.start_command_stream(command_generator, timeing_policy)
            gamepad.listen()

        except KeyboardInterrupt:
            print("killed with ctrl-c")
        finally:
            _safe_save_hdf5(logger, "before stream shutdown")
            _run_cleanup_step("stop command stream", spot.stop_command_stream)
            _run_cleanup_step("stop state stream", spot.stop_state_stream)
            print("stop game pad")
            _safe_save_hdf5(logger, "after stream shutdown")


if __name__ == "__main__":
    if not main():
        sys.exit(1)
