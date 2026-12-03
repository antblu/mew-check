"""Per-metric cooldowns with audio and desktop delivery off the camera loop."""
from __future__ import annotations

import shutil
import subprocess
import sys
from queue import Empty, Full, Queue
from threading import Thread

import numpy as np

from config import Alerts

MESSAGES = {
    "MOUTH_OPEN": "Lips have been parted for several seconds.",
    "POOR_POSTURE": "Posture has shifted from your upright baseline.",
    "LEFT": "Gaze is left of the primary monitor.",
    "RIGHT": "Gaze is right of the primary monitor.",
    "KEYBOARD": "Gaze is down toward the keyboard.",
    "AWAY": "Face is out of view.",
}

WINDOWS_TOAST = """
$ErrorActionPreference = 'Stop'
$null = [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime]
$null = [Windows.UI.Notifications.ToastNotification, Windows.UI.Notifications, ContentType=WindowsRuntime]
$template = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(
    [Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$lines = $template.GetElementsByTagName('text')
$null = $lines.Item(0).AppendChild($template.CreateTextNode('Mew Check'))
$null = $lines.Item(1).AppendChild($template.CreateTextNode('__MESSAGE__'))
$toast = [Windows.UI.Notifications.ToastNotification]::new($template)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier(
    'Microsoft.Windows.PowerShell').Show($toast)
"""


class Notifier:
    def __init__(self, config: Alerts) -> None:
        self.config = config
        self.cooldowns = {
            "mouth": config.mouth_cooldown,
            "posture": config.posture_cooldown,
            "attention": config.attention_cooldown,
        }
        self.last_alert: dict[str, float] = {}
        self.queue: Queue[str | None] = Queue(maxsize=3)
        self.worker: Thread | None = None

    def alert(self, metric: str, state: str, now: float) -> bool:
        if self.config.sound == "off" and not self.config.desktop_toast:
            return False
        if now - self.last_alert.get(metric, float("-inf")) < self.cooldowns[metric]:
            return False
        if self.worker is None:
            self.worker = Thread(target=self._deliver, name="alerts", daemon=True)
            self.worker.start()
        try:
            self.queue.put_nowait(state)
        except Full:
            return False
        self.last_alert[metric] = now
        return True

    def _deliver(self) -> None:
        sound = self.config.sound
        toasts = self.config.desktop_toast
        while (state := self.queue.get()) is not None:
            if sound == "chime":
                try:
                    self._chime()
                except Exception as error:
                    print(f"Chime unavailable, using system bell: {error}", file=sys.stderr)
                    sound = "bell"
            if sound == "bell":
                try:
                    self._bell()
                except (OSError, RuntimeError) as error:
                    print(f"System bell unavailable: {error}", file=sys.stderr)
                    sound = "off"
            if toasts:
                try:
                    self._toast(MESSAGES[state])
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"Desktop notifications unavailable: {error}", file=sys.stderr)
                    toasts = False

    @staticmethod
    def _chime() -> None:
        import sounddevice as sd

        rate = 24_000
        t = np.arange(int(rate * 0.24)) / rate
        envelope = np.sin(np.pi * t / 0.24) ** 2
        signal = (0.12 * envelope * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
        sd.play(signal, rate, blocking=True)

    @staticmethod
    def _bell() -> None:
        if sys.platform == "win32":
            import winsound

            winsound.MessageBeep()
        else:
            print("\a", end="", file=sys.stderr, flush=True)

    @staticmethod
    def _toast(message: str) -> None:
        if sys.platform == "win32":
            # Messages are fixed by this module, with no user-entered script content.
            script = WINDOWS_TOAST.replace("__MESSAGE__", message.replace("'", "''"))
            command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script]
        else:
            program = shutil.which("notify-send")
            if program is None:
                raise FileNotFoundError("notify-send")
            command = [program, "Mew Check", message]
        subprocess.run(command, check=True, timeout=3, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)

    def close(self) -> None:
        if self.worker is None:
            return
        # Discard reminders still queued when the user exits.
        while True:
            try:
                self.queue.get_nowait()
            except Empty:
                break
        self.queue.put_nowait(None)
        self.worker.join(timeout=4)
