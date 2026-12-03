"""Camera workers use a single latest-frame slot so Tk never waits for inference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Literal

from config import Config, save_config

if TYPE_CHECKING:
    from camera import Frame
    from detectors.face_attention import Face
    from detectors.posture import Pose
    from overlay import Readout

Mode = Literal["camera", "calibration", "monitor"]


@dataclass
class Preview:
    frame: Frame | None
    instruction: str = ""
    feedback: str = ""
    readout: Readout | None = None
    face: Face | None = None
    pose: Pose | None = None


class CameraWorker:
    def __init__(self, mode: Mode, config: Config, data_dir: Path, model_dir: Path) -> None:
        self.mode = mode
        self.config = config
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.stop = Event()
        self.sample = Event()
        self.events: SimpleQueue[tuple[str, str | Config]] = SimpleQueue()
        self.lock = Lock()
        self.latest: Preview | None = None
        self.thread = Thread(target=self.run, name=f"mew-{mode}", daemon=True)

    @property
    def closed(self) -> bool:
        return self.stop.is_set()

    def take_preview(self) -> Preview | None:
        with self.lock:
            preview, self.latest = self.latest, None
        return preview

    def publish(self, preview: Preview) -> None:
        with self.lock:
            self.latest = preview

    def calibration(
        self, frame: Frame | None, face: Face | None, pose: Pose | None,
        instruction: str, feedback: str,
    ) -> int:
        self.publish(Preview(frame, instruction, feedback, face=face, pose=pose))
        if self.sample.is_set():
            self.sample.clear()
            return 13
        return -1

    def update(
        self, frame: Frame | None, face: Face | None, pose: Pose | None, readout: Readout
    ) -> bool:
        self.publish(Preview(frame, readout=readout, face=face, pose=pose))
        return not self.closed

    def run(self) -> None:
        try:
            if self.mode == "camera":
                from camera import CameraCapture

                capture = CameraCapture(self.config.camera)
                try:
                    for _, frame in capture.frames():
                        if self.closed:
                            break
                        self.publish(Preview(frame))
                finally:
                    capture.close()
                return

            from calibration import CalibrationCancelled, calibrate
            from monitor import monitor, vision_camera

            self.events.put(("status", "Preparing the tracking models…"))
            with vision_camera(self.config, self.model_dir, self.stop.is_set) as observations:
                if self.closed:
                    return
                if self.mode == "calibration":
                    try:
                        calibrated = calibrate(
                            self.config, self, observations,
                            lambda message: self.events.put(("notice", message)),
                        )
                    except CalibrationCancelled:
                        return
                    if not self.closed:
                        save_config(calibrated, self.data_dir / "config.json")
                        self.events.put(("calibrated", calibrated))
                else:
                    monitor(self.config, observations, self.data_dir / "sessions.db",
                            self.update, lambda issue: self.events.put(("audio", issue)))
        except Exception as error:
            if not self.closed:
                self.events.put(("error", str(error)))
        finally:
            self.events.put(("done", ""))
