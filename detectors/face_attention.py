"""MediaPipe Face Landmarker and temporal lip and gaze classification."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path
from statistics import median

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision
from numpy.typing import NDArray

from config import Gaze, Mouth
from tracking import Hold

# Corners are ordered by increasing image X, for an unmirrored camera image.
EYES = (
    (33, 133, 159, 145, slice(468, 473)),
    (362, 263, 386, 374, slice(473, 478)),
)


@dataclass(frozen=True)
class Face:
    points: NDArray[np.float64]
    lip_gap: float
    jaw_open: float
    mouth_close: float
    yaw: float
    pitch: float
    roll: float
    eye_x: float | None
    eye_y: float | None
    interocular: float

    @property
    def lip_evidence(self) -> float:
        return self.lip_gap + 0.012 * (self.jaw_open - self.mouth_close)

    def gaze(self, fallback_x: float = 0.0, fallback_y: float = 0.0) -> tuple[float, float]:
        return (self.yaw + (self.eye_x if self.eye_x is not None else fallback_x),
                self.pitch + (self.eye_y if self.eye_y is not None else fallback_y))


def angles(matrix: NDArray[np.float64]) -> tuple[float, float, float]:
    """Extract yaw, pitch and roll from Rz(roll) @ Ry(yaw) @ Rx(pitch)."""
    rotation = matrix[:3, :3]
    horizontal = np.hypot(rotation[0, 0], rotation[1, 0])
    yaw = -degrees(atan2(-rotation[2, 0], horizontal))
    if horizontal < 1e-6:
        pitch = 0.0
        roll = -degrees(atan2(-rotation[0, 1], rotation[1, 1]))
    else:
        pitch = degrees(atan2(rotation[2, 1], rotation[2, 2]))
        roll = -degrees(atan2(rotation[1, 0], rotation[0, 0]))
    return yaw, pitch, roll


def _iris_offsets(points: NDArray[np.float64]) -> tuple[float, float] | None:
    offsets = []
    for left, right, top, bottom, iris in EYES:
        axis = points[right] - points[left]
        width = float(np.linalg.norm(axis))
        if width < 1:
            continue
        across = axis / width
        down = np.array([-across[1], across[0]])
        aperture = float((points[bottom] - points[top]) @ down)
        if aperture / width < 0.12:
            continue
        pupil = points[iris].mean(axis=0)
        corner_center = (points[left] + points[right]) / 2
        lid_center = (points[top] + points[bottom]) / 2
        offsets.append((-(pupil - corner_center) @ across / width,
                        (pupil - lid_center) @ down / width))
    if not offsets:
        return None
    x, y = np.mean(offsets, axis=0)
    return float(x), float(y)


class FaceDetector:
    def __init__(self, model: Path) -> None:
        self.task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        ))

    def close(self) -> None:
        self.task.close()

    def detect(self, image: mp.Image, timestamp_ms: int) -> Face | None:
        result = self.task.detect_for_video(image, timestamp_ms)
        if not (result.face_landmarks and result.facial_transformation_matrixes
                and result.face_blendshapes):
            return None
        landmarks = result.face_landmarks[0]
        if len(landmarks) < 478:
            return None
        points = np.array([(p.x * image.width, p.y * image.height) for p in landmarks])
        matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
        if not (np.isfinite(points).all() and np.isfinite(matrix).all()):
            return None

        forehead_to_chin = points[152] - points[10]
        height = float(np.linalg.norm(forehead_to_chin))
        interocular = float(np.linalg.norm(points[263] - points[33])) / image.width
        if height < 1 or interocular <= 0:
            return None
        face_vertical = forehead_to_chin / height
        lip_gap = max(0.0, float((points[14] - points[13]) @ face_vertical) / height)

        scores = {item.category_name: item.score for item in result.face_blendshapes[0]}
        yaw, pitch, roll = angles(matrix)
        iris = _iris_offsets(points)
        eye_x = eye_y = None
        if iris is not None:
            blend_x = (scores.get("eyeLookOutRight", 0) + scores.get("eyeLookInLeft", 0)
                       - scores.get("eyeLookInRight", 0) - scores.get("eyeLookOutLeft", 0)) / 2
            blend_y = (scores.get("eyeLookDownRight", 0) + scores.get("eyeLookDownLeft", 0)
                       - scores.get("eyeLookUpRight", 0) - scores.get("eyeLookUpLeft", 0)) / 2
            eye_x = 34.0 * iris[0] + 10.0 * blend_x
            eye_y = 42.0 * iris[1] + 12.0 * blend_y
        return Face(points, lip_gap, scores.get("jawOpen", 0.0), scores.get("mouthClose", 0.0),
                    yaw, pitch, roll, eye_x, eye_y, interocular)


class MouthTracker:
    def __init__(self, config: Mouth) -> None:
        self.config = config
        self.hold = Hold(config.hold_seconds)

    def update(self, face: Face | None, now: float) -> str:
        parted = (face is not None and face.lip_gap > self.config.gap_threshold
                  and face.lip_evidence > self.config.evidence_threshold)
        opened = self.hold.update(parted, now)
        if face is None:
            return "UNKNOWN"
        return "MOUTH_OPEN" if opened else "MOUTH_CLOSED"


class GazeTracker:
    def __init__(self, config: Gaze, initial_eye: tuple[float, float] = (0.0, 0.0)) -> None:
        self.config = config
        self.samples: deque[tuple[float, float, float]] = deque()
        self.missing_since: float | None = None
        self.state = "UNKNOWN"
        self.initial_eye = initial_eye
        self.last_eye = initial_eye

    def reset(self) -> None:
        self.samples.clear()
        self.missing_since = None
        self.state = "UNKNOWN"
        self.last_eye = self.initial_eye

    def update(self, face: Face | None, now: float) -> str:
        if face is None:
            if self.missing_since is None:
                self.missing_since = now
            if now - self.missing_since > self.config.away_seconds:
                self.samples.clear()
                self.state = "AWAY"
                self.last_eye = self.initial_eye
            return self.state

        self.missing_since = None
        if face.eye_x is not None and face.eye_y is not None:
            self.last_eye = face.eye_x, face.eye_y
        x, y = face.gaze(*self.last_eye)
        self.samples.append((now, x, y))
        while now - self.samples[0][0] > self.config.smoothing_seconds:
            self.samples.popleft()
        horizontal = median(sample[1] for sample in self.samples)
        vertical = median(sample[2] for sample in self.samples)
        if vertical >= self.config.down_boundary:
            self.state = "KEYBOARD"
        elif horizontal <= self.config.left_boundary:
            self.state = "LEFT"
        elif horizontal >= self.config.right_boundary:
            self.state = "RIGHT"
        else:
            self.state = "MONITOR"
        return self.state
