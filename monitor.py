"""Shared camera analysis and session processing for the desktop and CLI."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic, time

import cv2
import mediapipe as mp

from audio_guard import AudioGuard
from calibration import Observations
from camera import CameraCapture, Frame
from config import Config
from detectors.face_attention import Face, FaceDetector, GazeTracker, MouthTracker
from detectors.posture import Measurement, Pose, PoseDetector, PostureTracker
from logger import METRICS, SessionLog
from models import FACE_MODEL, POSE_MODEL, ensure_model
from notifier import Notifier
from overlay import Readout

Update = Callable[[Frame | None, Face | None, Pose | None, Readout], bool]


@contextmanager
def vision_camera(
    config: Config, model_dir: Path, stopping: Callable[[], bool] = lambda: False
) -> Iterator[Observations]:
    cv2.setNumThreads(1)
    with ExitStack() as scope:
        face_detector = FaceDetector(ensure_model(model_dir, FACE_MODEL))
        scope.callback(face_detector.close)
        pose_detector = PoseDetector(ensure_model(model_dir, POSE_MODEL),
                                     config.posture.min_visibility)
        scope.callback(pose_detector.close)
        capture = CameraCapture(config.camera)
        scope.callback(capture.close)

        def observations() -> Observations:
            timestamp_ms = -1
            for now, frame in capture.frames():
                if stopping():
                    break
                if frame is None:
                    yield now, None, None, None
                    continue
                timestamp_ms = max(timestamp_ms + 1, int(now * 1000))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                face = face_detector.detect(image, timestamp_ms)
                pose = pose_detector.detect(image, timestamp_ms) if face is not None else None
                yield now, frame, face, pose

        yield observations()


def monitor(
    config: Config, source: Observations, database: Path, update: Update,
    audio_status: Callable[[str], None] | None = None,
) -> None:
    with ExitStack() as scope:
        audio = AudioGuard(config.audio)
        scope.callback(audio.close)
        audio.start()
        if audio.error and audio_status is not None:
            audio_status(audio.error)
        notifier = Notifier(config.alerts)
        scope.callback(notifier.close)
        start_tick, start_epoch = monotonic(), time()

        def wall_time(tick: float) -> float:
            return start_epoch + (tick - start_tick)

        session = SessionLog(database, start_epoch)
        scope.callback(lambda: session.close(wall_time(monotonic())))
        initial_eye = ((config.baseline.center_eye_x, config.baseline.center_eye_y)
                       if config.baseline else (0.0, 0.0))
        gaze = GazeTracker(config.gaze, initial_eye)
        mouth = MouthTracker(config.mouth)
        posture = PostureTracker(config.posture, config.baseline)
        unknown = dict.fromkeys(METRICS, "UNKNOWN")
        last_frame: float | None = None
        period = 1.0 / config.camera.fps

        for now, frame, face, pose in source:
            if last_frame is not None and now - last_frame > max(0.75, 3 * period):
                session.record(wall_time(last_frame + period), unknown)
                gaze.reset()
                mouth.update(None, now)
                posture.update(None, now)
            last_frame = now if frame is not None else None
            if frame is None:
                gaze.reset()
                mouth.update(None, now)
                posture.update(None, now)
                states = unknown
            else:
                measurement = (Measurement.from_landmarks(face, pose)
                               if face is not None and pose is not None else None)
                states = {
                    "mouth": mouth.update(face, now),
                    "attention": gaze.update(face, now),
                    "posture": posture.update(measurement, now),
                }
            suppressed = audio.suppressed(monotonic())
            active = {}
            if states["mouth"] == "MOUTH_OPEN" and not suppressed:
                active["mouth"] = states["mouth"]
            if states["posture"] == "POOR_POSTURE":
                active["posture"] = states["posture"]
            if states["attention"] in config.alerts.attention_zones:
                active["attention"] = states["attention"]
            alerts = [(metric, state) for metric, state in active.items()
                      if notifier.alert(metric, state, now)]
            session.record(wall_time(now), states, alerts)
            readout = Readout(states, config.baseline, posture.deviation, suppressed,
                              set(active.values()))
            if not update(frame, face, pose, readout):
                break
