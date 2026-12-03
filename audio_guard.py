"""Optional PortAudio callback that retains only the suppression deadline."""
from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from config import Audio

if TYPE_CHECKING:
    from sounddevice import InputStream


class AudioGuard:
    def __init__(self, config: Audio) -> None:
        self.config = config
        self.error: str | None = None
        self._stream: InputStream | None = None
        self._quiet_until = float("-inf")

    def _callback(
        self, data: NDArray[np.float32], frames: int, time_info: object, status: object
    ) -> None:
        if frames and float(np.mean(np.square(data))) >= self.config.rms_threshold ** 2:
            self._quiet_until = monotonic() + self.config.suppress_seconds

    def start(self) -> None:
        if not self.config.enabled:
            return
        try:
            import sounddevice as sd

            device = sd.query_devices(kind="input")
            stream = sd.InputStream(channels=1, dtype="float32",
                                    samplerate=device["default_samplerate"],
                                    callback=self._callback)
            try:
                stream.start()
            except BaseException:
                stream.close()
                raise
            self._stream = stream
        except Exception as error:
            self.error = f"Microphone suppression unavailable: {error}"
            print(self.error, flush=True)

    def suppressed(self, now: float) -> bool:
        return now < self._quiet_until

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception as error:
                print(f"Could not close microphone: {error}", flush=True)
            self._stream = None
