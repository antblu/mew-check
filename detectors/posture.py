"""Upper-body pose measurements and sustained departure from upright posture."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees, isfinite
from pathlib import Path
from statistics import median

import mediapipe as mp
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

from config import Baseline, Posture
from detectors.face_attention import Face
from tracking import Hold


@dataclass(frozen=True)
class Pose:
    nose: tuple[float, float]
    left_shoulder: tuple[float, float]
    right_shoulder: tuple[float, float]
    shoulder_roll: float

    @property
    def shoulder_y(self) -> float:
        return (self.left_shoulder[1] + self.right_shoulder[1]) / 2


class PoseDetector:
    def __init__(self, model: Path, min_visibility: float) -> None:
        self.min_visibility = min_visibility
        self.task = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        ))

    def close(self) -> None:
        self.task.close()

    def detect(self, image: mp.Image, timestamp_ms: int) -> Pose | None:
        result = self.task.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        nose, left, right = (result.pose_landmarks[0][i] for i in (0, 11, 12))
        if any((p.visibility or 0.0) < self.min_visibility or not (
            isfinite(p.x) and 0 <= p.y <= 1 and 0 <= p.x <= 1
        ) for p in (nose, left, right)):
            return None
        # Order by image X so the slope is stable near zero.
        first, second = sorted((left, right), key=lambda p: p.x)
        dx = (second.x - first.x) * image.width
        dy = (second.y - first.y) * image.height
        return Pose((nose.x, nose.y), (left.x, left.y), (right.x, right.y),
                    degrees(atan2(dy, dx)))


@dataclass(frozen=True)
class Measurement:
    nose_y: float
    shoulder_y: float
    interocular: float
    head_roll: float
    shoulder_roll: float

    @classmethod
    def from_landmarks(cls, face: Face, pose: Pose) -> Measurement:
        return cls(pose.nose[1], pose.shoulder_y, face.interocular, face.roll, pose.shoulder_roll)


def upright_baseline(samples: list[Measurement]) -> Baseline:
    return Baseline(
        nose_y=median(sample.nose_y for sample in samples),
        shoulder_y=median(sample.shoulder_y for sample in samples),
        interocular=median(sample.interocular for sample in samples),
        head_roll=median(sample.head_roll for sample in samples),
        shoulder_roll=median(sample.shoulder_roll for sample in samples),
    )


@dataclass(frozen=True)
class Deviation:
    nose_drop: float
    shoulder_drop: float
    forward: float
    head_tilt: float
    shoulder_tilt: float

    @classmethod
    def from_baseline(cls, current: Measurement, baseline: Baseline) -> Deviation:
        head_tilt = (current.head_roll - baseline.head_roll + 180) % 360 - 180
        return cls(current.nose_y - baseline.nose_y,
                   current.shoulder_y - baseline.shoulder_y,
                   current.interocular / baseline.interocular - 1.0,
                   head_tilt, current.shoulder_roll - baseline.shoulder_roll)


class PostureTracker:
    def __init__(self, config: Posture, baseline: Baseline | None) -> None:
        self.config = config
        self.baseline = baseline
        self.hold = Hold(config.hold_seconds)
        self.deviation: Deviation | None = None

    def update(self, measurement: Measurement | None, now: float) -> str:
        self.deviation = None
        if measurement is None or self.baseline is None:
            self.hold.update(False, now)
            return "UNKNOWN"

        delta = Deviation.from_baseline(measurement, self.baseline)
        self.deviation = delta
        config = self.config
        slouch = (
            delta.nose_drop > config.nose_drop
            or (delta.shoulder_drop > config.shoulder_drop and delta.nose_drop > 0)
        )
        poor = (
            slouch or delta.forward > config.forward_increase
            or abs(delta.head_tilt) > config.head_tilt_degrees
            or abs(delta.shoulder_tilt) > config.shoulder_tilt_degrees
        )
        return "POOR_POSTURE" if self.hold.update(poor, now) else "GOOD_POSTURE"
