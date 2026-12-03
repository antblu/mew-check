"""OpenCV live preview, debug annotations and calibration prompts."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from camera import Frame
from config import Baseline
from detectors.face_attention import Face
from detectors.posture import Deviation, Pose

TITLE = "Mew Check"
GREEN = (115, 228, 173)
AMBER = (55, 192, 255)
BLUE = (235, 168, 65)
WHITE = (245, 245, 245)


@dataclass
class Readout:
    states: dict[str, str]
    baseline: Baseline | None
    deviation: Deviation | None
    suppressed: bool
    active: set[str] = field(default_factory=set)


def _point(coords: tuple[float, float] | NDArray[np.float64]) -> tuple[int, int]:
    x, y = coords
    return int(x), int(y)


def _caption(frame: Frame, lines: list[str], color: tuple[int, int, int] = WHITE) -> None:
    scale = min(0.59, max(0.38, frame.shape[1] / 1080))
    for row, label in enumerate(lines):
        point = (10, 24 + 23 * row)
        cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (12, 12, 12), 4, cv2.LINE_AA)
        cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)


def annotate(
    frame: Frame, face: Face | None, pose: Pose | None, baseline: Baseline | None
) -> None:
    height, width = frame.shape[:2]
    if baseline:
        for y in (baseline.nose_y, baseline.shoulder_y):
            cv2.line(frame, (0, round(y * height)), (width, round(y * height)), BLUE, 1)
    if pose:
        left = _point((pose.left_shoulder[0] * width, pose.left_shoulder[1] * height))
        right = _point((pose.right_shoulder[0] * width, pose.right_shoulder[1] * height))
        cv2.line(frame, left, right, GREEN, 2, cv2.LINE_AA)
        cv2.circle(frame, _point((pose.nose[0] * width, pose.nose[1] * height)), 3, GREEN, -1)
    if face:
        for index in (13, 14, 33, 263, 468, 473):
            cv2.circle(frame, _point(face.points[index]), 3, AMBER, -1, cv2.LINE_AA)
        cv2.line(frame, _point(face.points[13]), _point(face.points[14]), AMBER, 1, cv2.LINE_AA)
        origin = (face.points[468] + face.points[473]) / 2
        gaze_x, gaze_y = face.gaze()
        direction = np.clip(np.array([-gaze_x, gaze_y]) * 2, -100, 100)
        cv2.arrowedLine(frame, _point(origin), _point(origin + direction), GREEN, 2,
                        cv2.LINE_AA, tipLength=0.22)


class Window:
    def __init__(self) -> None:
        if sys.platform.startswith("linux") and not any(
            os.environ.get(key) for key in ("DISPLAY", "QT_QPA_PLATFORM")
        ):
            raise RuntimeError("An OpenCV window needs a graphical desktop. Use --headless.")
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 640, 480)
        self.closed = False

    def _show(self, frame: Frame) -> int:
        cv2.imshow(TITLE, frame)
        key = cv2.waitKey(1) & 0xFF
        try:
            self.closed = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            self.closed = True
        return key

    def close(self) -> None:
        if not self.closed:
            try:
                cv2.destroyWindow(TITLE)
            except cv2.error:
                pass
            self.closed = True

    def calibration(
        self, frame: Frame | None, face: Face | None, pose: Pose | None,
        instruction: str, feedback: str
    ) -> int:
        canvas = frame.copy() if frame is not None else np.zeros((480, 640, 3), np.uint8)
        annotate(canvas, face, pose, None)
        _caption(canvas, [instruction, feedback, "Enter or Space to start | Esc or Q to exit"])
        return self._show(canvas)

    def preview(
        self, frame: Frame | None, face: Face | None, pose: Pose | None,
        readout: Readout, debug: bool
    ) -> bool:
        canvas = frame.copy() if frame is not None else np.zeros((480, 640, 3), np.uint8)
        lines = ["{}  |  {}  |  {}".format(*(
            readout.states[metric] for metric in ("mouth", "attention", "posture")
        ))]
        if frame is None:
            lines.append("Camera unavailable. Reconnecting...")
        elif readout.baseline is None:
            lines.append("Run --calibrate to enable posture tracking")
        if readout.suppressed:
            lines.append("Microphone active: mouth alerts paused")
        if readout.active:
            lines.append("Active alerts: " + ", ".join(sorted(readout.active)))
        if debug:
            annotate(canvas, face, pose, readout.baseline)
            if face:
                x, y = face.gaze()
                lines += [
                    f"Lip gap {face.lip_gap:.3f}  Jaw {face.jaw_open:.2f}  Close {face.mouth_close:.2f}",
                    f"Yaw {face.yaw:+.1f}  Pitch {face.pitch:+.1f}  Roll {face.roll:+.1f}",
                    f"Gaze X {x:+.1f}  Y {y:+.1f}  Eye span {face.interocular:.3f}",
                ]
            if readout.deviation:
                delta = readout.deviation
                lines += [
                    f"Nose drop {delta.nose_drop:+.3f}  Shoulders {delta.shoulder_drop:+.3f}",
                    f"Lean {delta.forward:+.0%}  Head {delta.head_tilt:+.1f}  Shoulders {delta.shoulder_tilt:+.1f}",
                ]
        _caption(canvas, lines, AMBER if readout.active else WHITE)
        return self._show(canvas) not in (27, ord("q")) and not self.closed
