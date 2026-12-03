"""Guided calibration using time-based samples and robust median baselines."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from statistics import median
from typing import Protocol

from camera import Frame
from config import Config
from detectors.face_attention import Face
from detectors.posture import Measurement, Pose, upright_baseline

Observations = Iterator[tuple[float, Frame | None, Face | None, Pose | None]]


class CalibrationView(Protocol):
    @property
    def closed(self) -> bool: ...

    def calibration(
        self, frame: Frame | None, face: Face | None, pose: Pose | None,
        instruction: str, feedback: str,
    ) -> int: ...


class CalibrationCancelled(Exception):
    pass


@dataclass(frozen=True)
class Sample:
    lip_gap: float
    lip_evidence: float
    yaw: float
    pitch: float
    eye_x: float
    eye_y: float
    posture: Measurement | None

    @classmethod
    def from_landmarks(cls, face: Face, pose: Pose | None) -> Sample:
        posture = Measurement.from_landmarks(face, pose) if pose is not None else None
        return cls(face.lip_gap, face.lip_evidence, face.yaw, face.pitch,
                   face.eye_x or 0.0, face.eye_y or 0.0, posture)


def _collect(
    observations: Observations, window: CalibrationView, instruction: str, seconds: float,
    needs_pose: bool = False, needs_eyes: bool = False, notice: Callable[[str], None] = print,
) -> list[Sample]:
    print(instruction + " Press Enter or Space in the preview.", flush=True)
    started: float | None = None
    samples: list[Sample] = []
    frames = 0
    for now, frame, face, pose in observations:
        if frame is None and started is not None:
            started = None
            samples.clear()
            frames = 0
            notice("Camera disconnected. Restart this step when it reconnects.")
        if started is None:
            feedback = "Waiting for camera..." if frame is None else f"Ready for {seconds:g}s of samples"
        else:
            frames += 1
            if (face is not None and (not needs_eyes or face.eye_x is not None)
                    and (not needs_pose or pose is not None)):
                samples.append(Sample.from_landmarks(face, pose))
            remaining = max(0.0, seconds - (now - started))
            feedback = f"Hold still  {remaining:.1f}s  |  Valid samples {len(samples)}"
        key = window.calibration(frame, face, pose, instruction, feedback)
        if key in (27, ord("q")) or window.closed:
            raise CalibrationCancelled
        if started is None:
            if key in (13, 10, 32) and frame is not None:
                started = now
        elif now - started >= seconds:
            if len(samples) >= 3 and len(samples) >= frames * 0.65:
                return samples
            notice("Too few valid samples. Keep the requested features visible and repeat.")
            started = None
            samples.clear()
            frames = 0
    raise CalibrationCancelled


def _gaze_edge(
    observations: Observations, window: CalibrationView, instruction: str,
    axis: int, center: float, sign: int, notice: Callable[[str], None],
) -> float:
    while True:
        samples = _collect(observations, window, instruction, 2.0, needs_eyes=True, notice=notice)
        edge = median((sample.yaw + sample.eye_x, sample.pitch + sample.eye_y)[axis]
                      for sample in samples)
        if sign * (edge - center) >= 1.0:
            # A small margin keeps the measured edge across the boundary despite jitter.
            return center + 0.90 * (edge - center)
        notice("The gaze change was too small or in the opposite direction. Repeat this step.")


def calibrate(
    config: Config, window: CalibrationView, observations: Observations,
    notice: Callable[[str], None] = print,
) -> Config:
    neutral = _collect(observations, window, "Sit upright, lips sealed, eyes on screen center.",
                       3.0, needs_pose=True, needs_eyes=True, notice=notice)
    sealed_gap = median(sample.lip_gap for sample in neutral)
    sealed_evidence = median(sample.lip_evidence for sample in neutral)
    while True:
        parted = _collect(observations, window, "Part your lips slightly and keep still.", 3.0,
                          notice=notice)
        parted_gap = median(sample.lip_gap for sample in parted)
        parted_evidence = median(sample.lip_evidence for sample in parted)
        if parted_gap > sealed_gap + 0.002 and parted_evidence > sealed_evidence:
            break
        notice("The parted sample was too close to the sealed sample. Repeat this step.")

    center_x = median(sample.yaw + sample.eye_x for sample in neutral)
    center_y = median(sample.pitch + sample.eye_y for sample in neutral)
    left = _gaze_edge(observations, window, "Look at the left edge of the primary monitor.",
                      0, center_x, -1, notice)
    right = _gaze_edge(observations, window, "Look at the right edge of the primary monitor.",
                       0, center_x, 1, notice)
    down = _gaze_edge(observations, window, "Look down at the keyboard as you normally would.",
                      1, center_y, 1, notice)

    upright = upright_baseline([sample.posture for sample in neutral if sample.posture is not None])
    return replace(
        config,
        baseline=replace(upright, sealed_gap=sealed_gap, parted_gap=parted_gap,
                         center_yaw=median(sample.yaw for sample in neutral),
                         center_pitch=median(sample.pitch for sample in neutral),
                         center_eye_x=median(sample.eye_x for sample in neutral),
                         center_eye_y=median(sample.eye_y for sample in neutral)),
        mouth=replace(config.mouth, gap_threshold=(sealed_gap + parted_gap) / 2,
                      evidence_threshold=(sealed_evidence + parted_evidence) / 2),
        gaze=replace(config.gaze, center_x=center_x, center_y=center_y,
                     left_boundary=left, right_boundary=right, down_boundary=down),
    )
