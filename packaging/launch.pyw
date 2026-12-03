"""Start the packaged application from the extracted payload."""
from pathlib import Path
import ctypes
import sys

try:
    from desktop import main

    main(Path(sys._MEIPASS) / "models")
except Exception as error:
    ctypes.windll.user32.MessageBoxW(
        None, f"Mew Check could not start.\n\n{error}", "Mew Check", 0x10
    )
    raise
