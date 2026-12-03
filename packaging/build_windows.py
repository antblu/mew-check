"""Build a self-contained Windows x64 executable with PyInstaller."""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import MODEL_URLS, ensure_model


def build(models: Path, output_dir: Path) -> None:
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Run this script with 64-bit Python on Windows.")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_files = [ensure_model(models, name) for name in MODEL_URLS]
    with TemporaryDirectory(prefix="mew-check-build-") as scratch:
        work = Path(scratch)
        command = [
            sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--noupx",
            "--onefile", "--windowed", "--name", "MewCheck-Windows-x64",
            "--paths", str(ROOT), "--specpath", str(work), "--workpath", str(work / "pyi"),
            "--distpath", str(output_dir), "--collect-binaries", "mediapipe",
            "--collect-binaries", "_sounddevice_data", "--hidden-import", "_sounddevice_data",
            "--add-data", f"{ROOT / 'LICENSE'}:.",
        ]
        for path in model_files:
            command.extend(("--add-data", f"{path}:models"))
        command.append(str(ROOT / "packaging" / "launch.pyw"))
        subprocess.run(command, cwd=work, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    build(args.models.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
