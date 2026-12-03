# Mew Check

Mew Check uses a webcam to track sustained lip separation, five gaze zones, and posture relative to an upright baseline. Lip separation is a proxy for mouth breathing. The app measures lip position and has no airflow sensor.

Video and optional microphone audio are processed in memory. When running from source, the first calibration or monitoring run downloads the two versioned MediaPipe models from Google into `./models/`. Later runs work offline with cached models. The app writes calibration measurements and settings to `config.json` and timestamps, state transitions, and alert counts to `sessions.db`. It never saves video frames or audio.

## Windows desktop app

Double-click `dist/MewCheck-Windows-x64.exe` on Windows 10 or 11 (64-bit). The executable includes Python and both models and unpacks a temporary copy at launch. Settings and history persist in `%LOCALAPPDATA%\Mew Check`. Enable Windows camera access for desktop apps before calibration.

The first-run wizard walks through **Welcome → Camera → Calibration → Ready**. If the wrong camera opens, enter its device index and select **Use camera**. Start each calibration sample when prompted, choose your reminders, then select **Start monitoring**. You can hide the preview, toggle landmarks, or open History while monitoring continues. **Stop monitoring** ends the current session. **Settings** lets you change preferences or run calibration again.

## Run from source

Use 64-bit Python 3.11–3.13 on Windows or Linux (x86-64, glibc 2.28+). Run commands from a writable folder containing the project. The pinned MediaPipe package requires the OpenCV contrib wheel, which includes the standard `cv2` API. Installing another OpenCV wheel in the same environment can break that shared namespace.

**Windows (PowerShell)**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe desktop.py
```

Enable camera access for desktop apps. Enable microphone access too if you turn on audio suppression.

**Linux**

```bash
# Debian/Ubuntu system packages for Tk, OpenCV and optional audio
sudo apt install python3-venv python3-tk libgl1 libglib2.0-0 libportaudio2

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python desktop.py
```

Calibration and the preview require a graphical desktop. The camera must be accessible to your user.

## Command-line calibration and monitoring

Focus the calibration window and press **Enter** or **Space** to start each sample. Keep your nose and both shoulders in frame. Sit upright with lips sealed while looking at the screen center for 3 seconds, then part your lips slightly for 3 seconds. Look at the left screen edge, right screen edge, and keyboard for 2 seconds each. The wizard retries steps with weak or insufficient readings. It writes `config.json` only after all five steps succeed. Recalibrate after moving the camera or changing your seating position.

Use your virtual environment's Python for these commands.

```bash
python main.py --calibrate       # Run the OpenCV calibration wizard
python main.py                   # Live status preview
python main.py --headless        # Background operation without a window
python main.py --debug           # Landmarks, gaze arrow, baseline lines and live metrics
python main.py --camera 1        # Select a different webcam for this run
python main.py --stats           # Daily totals and per-session summaries
```

Press **Ctrl+C** to stop. In the window you can also press **Q** or **Esc**, or close it. The app retries an unavailable webcam automatically. Before calibration, lip and gaze tracking use defaults and posture is reported as unknown. Gaze labels use your left and right. A working camera with no face in view for over 2 seconds registers **AWAY**. Camera outages are excluded from tracking time.

## Tune settings

Edit `config.json` after calibration, then restart the app. The percentages in `--stats` use the time each metric had a known state. Alert counts record reminders queued for delivery. Microphone activity pauses only the lip alert, so talking can still contribute to measured lip separation.

| Setting | How to tune |
| --- | --- |
| `camera.fps`, `width`, `height`, `index` | Default 8 FPS at 640 × 480 on camera 0. Raise the frame rate if the preview is too slow. |
| `mouth.gap_threshold`, `evidence_threshold`, `hold_seconds` | Calibration sets both thresholds at the midpoints of the sealed and parted samples. Increase the thresholds or the 3-second hold to reduce sensitivity. |
| `gaze.left_boundary`, `right_boundary`, `down_boundary` | Boundaries sit near the measured targets on a fused head-and-eye scale. Move them farther from center to widen the monitor zone. The median smoothing window accepts 0.5–1.0 seconds. |
| `posture.nose_drop`, `shoulder_drop`, `forward_increase`, tilt thresholds | Drops are fractions of image height. Forward lean defaults to a 15% increase in eye span. Tilt thresholds are in degrees. Deviations must persist for 5 seconds by default. |
| `audio.enabled`, `rms_threshold`, `suppress_seconds` | Set `enabled` to `true` to monitor default-microphone volume. Raise the normalized RMS threshold if background noise pauses alerts. The default pause is 2 seconds after the last loud block. |
| `alerts.sound`, `desktop_toast`, cooldowns, `attention_zones` | Choose `bell`, `chime`, or `off`. Enable toasts for a local desktop session with `notify-send` on Linux or Windows PowerShell. Add any of `LEFT`, `RIGHT`, `KEYBOARD`, `AWAY` to `attention_zones` to enable gaze reminders. Cooldowns are per metric. |

## Build the Windows executable

With 64-bit Python and Tcl/Tk installed on Windows, run these commands from the project directory. The build script packages the app, the native libraries, and both models into one executable.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pyinstaller==6.22.0
.\.venv\Scripts\python.exe packaging\build_windows.py
```
