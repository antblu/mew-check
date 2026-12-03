"""Run or calibrate Mew Check, or print summaries from the local SQLite database."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING
from dataclasses import replace

from config import CONFIG_PATH, DATABASE_PATH, MODELS_DIR, Config, load_config, save_config
from logger import print_stats

if TYPE_CHECKING:
    from camera import Frame
    from detectors.face_attention import Face
    from detectors.posture import Pose
    from overlay import Readout


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true", help="run the guided calibration wizard")
    mode.add_argument("--stats", action="store_true", help="print daily and per-session statistics")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true", help="run without a preview window")
    display.add_argument("--debug", action="store_true", help="draw landmark and metric diagnostics")
    parser.add_argument("--camera", type=int, metavar="INDEX", help="override the webcam index")
    args = parser.parse_args(argv)
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be nonnegative")
    if args.calibrate and args.headless:
        parser.error("--calibrate requires the preview window")
    if args.stats and (args.headless or args.debug or args.camera is not None):
        parser.error("--stats does not take camera or preview options")
    return args


def run_camera(config: Config, args: argparse.Namespace) -> None:
    from calibration import CalibrationCancelled, calibrate
    from monitor import monitor, vision_camera
    from overlay import Window

    with ExitStack() as scope:
        window = None if args.headless else Window()
        if window is not None:
            scope.callback(window.close)
        observations = scope.enter_context(vision_camera(config, MODELS_DIR))

        if args.calibrate and window is not None:
            try:
                calibrated = calibrate(config, window, observations)
            except CalibrationCancelled:
                print("Calibration cancelled.", flush=True)
            else:
                save_config(calibrated)
                print(f"Calibration saved to {CONFIG_PATH}.", flush=True)
            return

        if config.baseline is None:
            print("Run --calibrate to enable posture tracking and tune lip and gaze thresholds.",
                  flush=True)
        print(f"Monitoring camera {config.camera.index} at up to {config.camera.fps:g} FPS. "
              "Press Ctrl+C to stop.", flush=True)

        def update(
            frame: Frame | None, face: Face | None, pose: Pose | None, readout: Readout
        ) -> bool:
            return window is None or window.preview(frame, face, pose, readout, args.debug)

        monitor(config, observations, DATABASE_PATH, update)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.stats:
            print_stats(DATABASE_PATH, sys.stdout)
        else:
            config = load_config()
            if args.camera is not None:
                config = replace(config, camera=replace(config.camera, index=args.camera))
            run_camera(config, args)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    except ImportError as error:
        print(f"Could not load a dependency: {error}. Install requirements.txt and check "
              "the platform setup in README.md.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Mew Check: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # cv2.error derives directly from Exception in some wheels.
        if type(error).__module__ != "cv2":
            raise
        print(f"OpenCV: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
