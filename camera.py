"""Paced webcam capture and retry after an unavailable device or failed frame."""
from __future__ import annotations

from collections.abc import Iterator
from time import monotonic, sleep

import cv2
import numpy as np
from numpy.typing import NDArray

from config import Camera

Frame = NDArray[np.uint8]


class CameraCapture:
    def __init__(self, config: Camera) -> None:
        self.config = config
        self.device: cv2.VideoCapture | None = None
        self.retry_at = 0.0
        self.waiting = False

    def close(self) -> None:
        if self.device is not None:
            self.device.release()
            self.device = None

    def read(self) -> Frame | None:
        now = monotonic()
        if now < self.retry_at:
            return None
        config = self.config
        try:
            if self.device is None:
                self.device = cv2.VideoCapture(config.index)
                if self.device.isOpened():
                    self.device.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
                    self.device.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
                    self.device.set(cv2.CAP_PROP_FPS, config.fps)
                    self.device.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if self.device.isOpened():
                ok, frame = self.device.read()
                if ok and frame is not None and frame.size:
                    if self.waiting:
                        print(f"Camera {config.index} connected.", flush=True)
                        self.waiting = False
                    # Limit inference size even if the camera ignores the requested resolution.
                    height, width = frame.shape[:2]
                    scale = min(config.width / width, config.height / height, 1.0)
                    if scale < 1:
                        frame = cv2.resize(frame, (max(1, round(width * scale)),
                                                   max(1, round(height * scale))),
                                           interpolation=cv2.INTER_AREA)
                    return frame
        except cv2.error as error:
            if not self.waiting:
                print(f"Camera error: {error}", flush=True)

        self.close()
        if not self.waiting:
            print(f"Camera {config.index} unavailable. Retrying every "
                  f"{config.reconnect_seconds:g}s.", flush=True)
            self.waiting = True
        self.retry_at = monotonic() + config.reconnect_seconds
        return None

    def frames(self) -> Iterator[tuple[float, Frame | None]]:
        period = 1.0 / self.config.fps
        next_frame = monotonic()
        while True:
            sleep(max(0.0, next_frame - monotonic()))
            next_frame = monotonic() + period
            frame = self.read()
            yield monotonic(), frame
