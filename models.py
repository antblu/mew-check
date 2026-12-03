"""Download the two versioned Google MediaPipe task bundles on first use."""
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import is_zipfile

MODEL_ROOT = "https://storage.googleapis.com/mediapipe-models"
FACE_MODEL = "face_landmarker.task"
POSE_MODEL = "pose_landmarker_lite.task"
MODEL_URLS = {
    FACE_MODEL: f"{MODEL_ROOT}/face_landmarker/face_landmarker/float16/1/{FACE_MODEL}",
    POSE_MODEL: f"{MODEL_ROOT}/pose_landmarker/pose_landmarker_lite/float16/1/{POSE_MODEL}",
}


def ensure_model(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    if target.is_file() and is_zipfile(target):
        return target

    print(f"Downloading {name} from Google MediaPipe…", flush=True)
    temporary: Path | None = None
    try:
        with urlopen(MODEL_URLS[name], timeout=30) as response:
            with NamedTemporaryFile("wb", dir=directory, delete=False) as output:
                temporary = Path(output.name)
                copyfileobj(response, output)
        if not is_zipfile(temporary):
            raise OSError("Downloaded file is not a MediaPipe task bundle")
        temporary.replace(target)
    except OSError as error:
        raise RuntimeError(f"Could not download {name} to {directory}: {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
