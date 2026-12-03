"""Configuration and calibration baselines stored as local JSON."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar

CONFIG_PATH = Path("config.json")
MODELS_DIR = Path("models")
DATABASE_PATH = Path("sessions.db")


@dataclass(frozen=True)
class Camera:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: float = 8.0
    reconnect_seconds: float = 2.0


@dataclass(frozen=True)
class Mouth:
    gap_threshold: float = 0.017
    evidence_threshold: float = 0.017
    hold_seconds: float = 3.0


@dataclass(frozen=True)
class Gaze:
    center_x: float = 0.0
    center_y: float = 0.0
    left_boundary: float = -11.0
    right_boundary: float = 11.0
    down_boundary: float = 12.0
    smoothing_seconds: float = 0.75
    away_seconds: float = 2.0


@dataclass(frozen=True)
class Posture:
    hold_seconds: float = 5.0
    nose_drop: float = 0.055
    shoulder_drop: float = 0.04
    forward_increase: float = 0.15
    head_tilt_degrees: float = 12.0
    shoulder_tilt_degrees: float = 10.0
    min_visibility: float = 0.55


@dataclass(frozen=True)
class Audio:
    enabled: bool = False
    rms_threshold: float = 0.025
    suppress_seconds: float = 2.0


@dataclass(frozen=True)
class Alerts:
    sound: str = "bell"
    desktop_toast: bool = False
    mouth_cooldown: float = 60.0
    posture_cooldown: float = 90.0
    attention_cooldown: float = 60.0
    attention_zones: tuple[str, ...] = ()


@dataclass(frozen=True)
class Baseline:
    nose_y: float
    shoulder_y: float
    interocular: float
    head_roll: float
    shoulder_roll: float
    sealed_gap: float = 0.0
    parted_gap: float = 0.0
    center_yaw: float = 0.0
    center_pitch: float = 0.0
    center_eye_x: float = 0.0
    center_eye_y: float = 0.0


@dataclass(frozen=True)
class Config:
    camera: Camera = field(default_factory=Camera)
    mouth: Mouth = field(default_factory=Mouth)
    gaze: Gaze = field(default_factory=Gaze)
    posture: Posture = field(default_factory=Posture)
    audio: Audio = field(default_factory=Audio)
    alerts: Alerts = field(default_factory=Alerts)
    baseline: Baseline | None = None


T = TypeVar("T", Camera, Mouth, Gaze, Posture, Audio, Alerts, Baseline)


def _section(defaults: T, data: object, name: str) -> T:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    updates = {}
    for item in fields(defaults):
        if item.name not in data:
            continue
        value = data[item.name]
        original = getattr(defaults, item.name)
        expected = type(original)
        valid = type(value) is expected
        if expected is float:
            valid = type(value) in (int, float) and math.isfinite(value)
        elif expected is tuple:
            valid = isinstance(value, list) and all(isinstance(entry, str) for entry in value)
            if valid:
                value = tuple(value)
        if not valid:
            raise ValueError(f"Invalid value for {name}.{item.name}")
        updates[item.name] = value
    return replace(defaults, **updates)


def load_config(path: Path = CONFIG_PATH) -> Config:
    try:
        with path.open(encoding="utf-8") as source:
            data = json.load(source)
    except FileNotFoundError:
        return Config()
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")

    defaults = Config()
    baseline = data.get("baseline")
    if baseline is not None:
        required = {"nose_y", "shoulder_y", "interocular", "head_roll", "shoulder_roll"}
        if not isinstance(baseline, dict) or not required <= baseline.keys():
            raise ValueError("baseline is incomplete. Run --calibrate to create it.")
        baseline = _section(Baseline(0., 0., 0., 0., 0.), baseline, "baseline")
        if baseline.interocular <= 0:
            raise ValueError("baseline.interocular must be positive")

    config = Config(
        camera=_section(defaults.camera, data.get("camera", {}), "camera"),
        mouth=_section(defaults.mouth, data.get("mouth", {}), "mouth"),
        gaze=_section(defaults.gaze, data.get("gaze", {}), "gaze"),
        posture=_section(defaults.posture, data.get("posture", {}), "posture"),
        audio=_section(defaults.audio, data.get("audio", {}), "audio"),
        alerts=_section(defaults.alerts, data.get("alerts", {}), "alerts"),
        baseline=baseline,
    )
    _validate(config)
    return config


def _validate(config: Config) -> None:
    camera, mouth, gaze = config.camera, config.mouth, config.gaze
    posture, audio, alerts = config.posture, config.audio, config.alerts
    if camera.index < 0 or min(camera.width, camera.height, camera.fps) <= 0:
        raise ValueError("camera requires a nonnegative index and positive dimensions and FPS")
    if not 0.5 <= gaze.smoothing_seconds <= 1.0 or not (
        gaze.left_boundary < gaze.center_x < gaze.right_boundary
        and gaze.center_y < gaze.down_boundary
    ):
        raise ValueError("gaze requires ordered boundaries and 0.5–1.0 smoothing seconds")
    if not 0 <= posture.min_visibility <= 1 or not 0 < audio.rms_threshold <= 1:
        raise ValueError("Check posture.min_visibility and audio.rms_threshold")
    if min(camera.reconnect_seconds, gaze.away_seconds, mouth.gap_threshold) <= 0:
        raise ValueError("Retry interval, away interval and lip gap threshold must be positive")
    if min(mouth.hold_seconds, posture.hold_seconds, posture.nose_drop,
           posture.shoulder_drop, posture.forward_increase, posture.head_tilt_degrees,
           posture.shoulder_tilt_degrees, audio.suppress_seconds, alerts.mouth_cooldown,
           alerts.posture_cooldown, alerts.attention_cooldown) < 0:
        raise ValueError("Hold times, cooldowns and posture thresholds must be nonnegative")
    if alerts.sound not in {"off", "bell", "chime"}:
        raise ValueError("alerts.sound must be off, bell or chime")
    if set(alerts.attention_zones) - {"LEFT", "RIGHT", "KEYBOARD", "AWAY"}:
        raise ValueError("alerts.attention_zones can contain LEFT, RIGHT, KEYBOARD and AWAY")


def save_config(config: Config, path: Path = CONFIG_PATH) -> None:
    _validate(config)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump(asdict(config), out, indent=2, allow_nan=False)
            out.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
