"""Mew Check's first-run setup, live camera view and local session history."""
from __future__ import annotations

import os
import sqlite3
import sys
import tkinter as tk
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from queue import Empty
from time import monotonic
from tkinter import ttk
from typing import TYPE_CHECKING, Callable

from PIL import Image, ImageTk

from config import Config, load_config, save_config
from desktop_worker import CameraWorker, Mode, Preview
from logger import Totals, ZONES, collect_stats

if TYPE_CHECKING:
    from camera import Frame

BG = "#101714"
SURFACE = "#18221D"
RAISED = "#223028"
LINE = "#3A4D41"
TEXT = "#F0F5EE"
MUTED = "#ADC0B2"
ACCENT = "#D2F689"
INK = "#1C2A12"
AMBER = "#F3CA89"
VIEW = "#0B100E"
FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"

STATES = {
    "UNKNOWN": "Waiting for tracking",
    "MOUTH_CLOSED": "No sustained opening",
    "MOUTH_OPEN": "Lips parted",
    "MONITOR": "Primary monitor",
    "LEFT": "Left of monitor",
    "RIGHT": "Right of monitor",
    "KEYBOARD": "Keyboard",
    "AWAY": "Face out of view",
    "GOOD_POSTURE": "Upright",
    "POOR_POSTURE": "Posture shifted",
}
SETUP = ("Welcome", "Camera", "Calibration", "Ready")
NAVIGATION = ("Live", "History", "Settings")
CALIBRATION_STEPS = ("Screen center", "Part lips", "Left edge", "Right edge", "Keyboard")


def data_directory(packaged: bool = False) -> Path:
    if packaged and sys.platform == "win32":
        location = os.environ.get("LOCALAPPDATA")
        root = Path(location) if location else Path.home() / "AppData" / "Local"
        return root / "Mew Check"
    return Path.cwd()


def label(parent: tk.Misc, text: str = "", *, size: int = 11, bold: bool = False,
          fg: str = TEXT, bg: str = BG, wrap: int = 0) -> tk.Label:
    return tk.Label(parent, text=text, font=(FONT, size, "bold" if bold else "normal"),
                    fg=fg, bg=bg, wraplength=wrap, justify="left", anchor="w")


def panel(parent: tk.Misc, color: str = SURFACE) -> tk.Frame:
    return tk.Frame(parent, bg=color, highlightbackground=LINE, highlightthickness=1)


def button(parent: tk.Misc, name: str, action: Callable[[], None],
           primary: bool = False) -> ttk.Button:
    return ttk.Button(parent, text=name, command=action,
                      style="Primary.TButton" if primary else "Mew.TButton")


class Viewfinder(tk.Canvas):
    def __init__(self, parent: tk.Misc, message: str) -> None:
        super().__init__(parent, bg=VIEW, highlightthickness=0, width=460, height=304)
        self.message = message
        self.frame: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.bind("<Configure>", lambda _event: self.draw())

    def update(self, frame: Frame | None = None, message: str = "") -> None:
        self.frame = None if frame is None else Image.fromarray(frame[:, :, ::-1])
        self.message = message
        self.draw()

    def draw(self) -> None:
        width, height = self.winfo_width(), self.winfo_height()
        if width <= 1 or height <= 1:
            return
        self.delete("all")
        if self.frame is not None:
            scale = min(width / self.frame.width, height / self.frame.height)
            dimensions = (max(1, round(self.frame.width * scale)),
                          max(1, round(self.frame.height * scale)))
            self.photo = ImageTk.PhotoImage(self.frame.resize(dimensions, Image.Resampling.BILINEAR))
            self.create_image(width // 2, height // 2, image=self.photo)
            return
        self.photo = None
        x, y = width / 2, height / 2 - 13
        for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            xx, yy = x + sx * 43, y + sy * 33
            self.create_line(xx - sx * 17, yy, xx, yy, xx, yy - sy * 14, fill=MUTED, width=2)
        self.create_oval(x - 12, y - 12, x + 12, y + 12, outline=LINE, width=2)
        self.create_text(x, y + 61, text=self.message, width=max(160, width - 40),
                         fill=MUTED, font=(FONT, 10), justify="center")


class MewCheck:
    def __init__(self, root: tk.Tk, data_dir: Path, model_dir: Path | None = None) -> None:
        self.root, self.data_dir = root, data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir = model_dir if model_dir is not None else self.data_dir / "models"
        self.config_path = data_dir / "config.json"
        self.error = ""
        try:
            self.config = load_config(self.config_path)
        except (OSError, ValueError) as error:
            self.config = Config()
            self.error = f"Settings could not be loaded. A new calibration can replace them. {error}"
        self.worker: CameraWorker | None = None
        self.pending: Mode | None = None
        self.closing = False
        self.close_at = 0.0
        self.preview_ready = False
        self.calibration_step = 0
        self.calibration_instruction = ""
        self.audio_warning = ""
        self.debug = tk.BooleanVar(root)
        self.preview_enabled = tk.BooleanVar(root, value=True)
        self.setup_index = self.config.camera.index
        self.camera_index = tk.StringVar(root, value=str(self.setup_index))
        self.history_group = tk.StringVar(root, value="Days")
        self.root.title("Mew Check")
        width = min(1060, root.winfo_screenwidth() - 80)
        height = min(715, root.winfo_screenheight() - 85)
        self.root.geometry(f"{max(800, width)}x{max(620, height)}")
        self.root.minsize(800, 620)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.style()
        self.open("Live" if self.config.baseline else "Welcome")
        self.root.after(60, self.poll)

    def style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=SURFACE, foreground=TEXT,
                        fieldbackground=RAISED, bordercolor=LINE, focuscolor=ACCENT,
                        lightcolor=LINE, darkcolor=LINE, arrowcolor=TEXT, troughcolor=VIEW)
        for name, bg, fg, hover in (
            ("Mew.TButton", RAISED, TEXT, "#35483B"),
            ("Primary.TButton", ACCENT, INK, "#E5FFB5"),
        ):
            style.configure(name, padding=(14, 9), background=bg, foreground=fg,
                            focuscolor=LINE if name.startswith("Primary") else ACCENT,
                            font=(FONT, 10, "bold"), borderwidth=1)
            style.map(name, background=[("disabled", SURFACE), ("active", hover)],
                      foreground=[("disabled", MUTED)],
                      bordercolor=[("focus", ACCENT if bg != ACCENT else INK)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, bordercolor=LINE,
                        lightcolor=ACCENT, darkcolor=ACCENT, thickness=6)
        style.configure("Treeview", rowheight=34, background=SURFACE, fieldbackground=SURFACE)
        style.configure("Treeview.Heading", padding=(6, 7), background=RAISED, foreground=TEXT)
        style.map("Treeview", background=[("selected", "#3B5235")], foreground=[("selected", TEXT)])
        style.map("TCheckbutton", background=[("active", RAISED)], foreground=[("active", TEXT)])
        style.map("TCombobox", fieldbackground=[("readonly", RAISED)], foreground=[("readonly", TEXT)])

    def open(self, screen: str) -> None:
        self.screen = screen
        for child in self.root.winfo_children():
            child.destroy()
        self.view: Viewfinder | None = None
        self.hero_status: tk.Label | None = None
        self.next_button: ttk.Button | None = None
        self.progress: ttk.Progressbar | None = None
        self.step_rows: list[tk.Label] = []
        self.metric_values: dict[str, tk.Label] = {}
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)
        top = tk.Frame(shell, bg=SURFACE, padx=26, pady=12)
        top.pack(fill="x")
        logo = tk.Canvas(top, width=28, height=28, bg=SURFACE, highlightthickness=0)
        logo.pack(side="left", padx=(0, 9))
        logo.create_rectangle(2, 2, 26, 26, fill=ACCENT, outline="")
        logo.create_line(6, 15, 10, 15, 13, 9, 17, 20, 20, 13, 23, 13, fill=INK, width=2)
        label(top, "Mew Check", size=15, bold=True, bg=SURFACE).pack(side="left")
        label(top, "On-device tracking", fg=MUTED, bg=SURFACE, size=9).pack(side="right")
        tk.Frame(shell, bg=LINE, height=1).pack(fill="x")
        body = tk.Frame(shell, bg=BG, padx=24, pady=22)
        body.pack(fill="both", expand=True)
        rail = tk.Frame(body, bg=BG, width=152)
        rail.pack(side="left", fill="y", padx=(0, 20))
        rail.pack_propagate(False)
        sequence = SETUP if screen in SETUP else NAVIGATION
        for index, name in enumerate(sequence, start=1):
            if sequence == SETUP:
                current = name == screen
                color = ACCENT if current else MUTED
                row = label(rail, f"{index:02d}   {name}", size=10, bold=current, fg=color,
                            bg=RAISED if current else BG)
                row.configure(padx=12, pady=9)
                row.pack(fill="x", pady=(0, 5))
            else:
                control = button(rail, name, lambda target=name: self.open(target), name == screen)
                control.pack(fill="x", pady=(0, 7))
        self.page = tk.Frame(body, bg=BG)
        self.page.pack(side="left", fill="both", expand=True)
        self.status = label(shell, self.error or "Frames and audio stay on this device.",
                            fg=AMBER if self.error else MUTED, size=9, bg=SURFACE, wrap=710)
        self.status.configure(padx=26, pady=8)
        self.status.pack(fill="x", side="bottom")
        getattr(self, f"show_{screen.lower()}")()

    def title(self, name: str, detail: str) -> None:
        label(self.page, name, size=25, bold=True).pack(fill="x")
        label(self.page, detail, fg=MUTED, wrap=650).pack(fill="x", pady=(3, 15))

    def actions(self) -> tk.Frame:
        row = tk.Frame(self.page, bg=BG)
        row.pack(side="bottom", fill="x", pady=(10, 0))
        return row

    def show_welcome(self) -> None:
        self.title("Set up Mew Check", "Calibrate to your seat, screen and camera before starting.")
        actions = self.actions()
        button(actions, "Set up camera", lambda: self.go_camera(), True).pack(side="right")
        card = panel(self.page)
        card.pack(fill="x")
        inner = tk.Frame(card, bg=SURFACE, padx=24, pady=18)
        inner.pack(fill="both", expand=True)
        label(inner, "What you’ll track", size=16, bold=True, bg=SURFACE).pack(fill="x", pady=(0, 8))
        for name, desc in (
            ("Lip separation", "Measures sustained lip opening as a proxy for mouth breathing."),
            ("Gaze zone", "Estimates whether you’re looking at your screen, desk or to either side."),
            ("Posture", "Compares your head and shoulders with your upright baseline."),
        ):
            tk.Frame(inner, height=1, bg=LINE).pack(fill="x", pady=(6, 7))
            label(inner, name, size=12, bold=True, bg=SURFACE).pack(fill="x")
            label(inner, desc, fg=MUTED, bg=SURFACE, wrap=475).pack(fill="x", pady=(1, 2))
        self.status.configure(text=self.error or "The camera starts when you choose Set up camera.")

    def go_camera(self) -> None:
        if self.screen != "Calibration":
            self.setup_index = self.config.camera.index
            self.camera_index.set(str(self.setup_index))
        self.open("Camera")
        self.schedule("camera")

    def camera_view(self, parent: tk.Misc, message: str) -> None:
        self.view = Viewfinder(parent, message)
        self.view.pack(fill="both", expand=True, padx=1, pady=1)

    def show_camera(self) -> None:
        self.title("Position your camera", "Frame your face and both shoulders, then check the preview.")
        actions = self.actions()
        button(actions, "Back", self.back_from_camera).pack(side="left")
        self.next_button = button(actions, "Continue to calibration", self.go_calibration, True)
        self.next_button.pack(side="right")
        self.next_button.state(["disabled"])
        controls = tk.Frame(self.page, bg=BG)
        controls.pack(side="bottom", fill="x", pady=(10, 0))
        label(controls, "Camera index", bold=True).pack(side="left", padx=(0, 8))
        index = ttk.Spinbox(controls, textvariable=self.camera_index, from_=0, to=32, width=5)
        index.pack(side="left")
        index.bind("<Return>", lambda _event: self.apply_camera())
        button(controls, "Use camera", self.apply_camera).pack(side="left", padx=8)
        self.hero_status = label(controls, "Opening camera…", fg=MUTED, wrap=260, size=9)
        self.hero_status.pack(side="left", padx=5)
        self.camera_view(panel_for(self.page), "Opening camera…")

    def back_from_camera(self) -> None:
        self.schedule(None)
        self.open("Settings" if self.config.baseline else "Welcome")

    def apply_camera(self) -> None:
        try:
            index = int(self.camera_index.get())
            if index < 0:
                raise ValueError
        except ValueError:
            self.set_status("Enter a nonnegative camera index.", warning=True)
            return
        self.setup_index = index
        self.schedule("camera")

    def go_calibration(self) -> None:
        self.calibration_step = 0
        self.calibration_instruction = ""
        self.open("Calibration")
        self.schedule("calibration")

    def show_calibration(self) -> None:
        self.title("Calibrate tracking", "Complete each sample from your normal seated position.")
        actions = self.actions()
        button(actions, "Back to camera", self.go_camera).pack(side="left")
        self.next_button = button(actions, "Start sample", self.start_sample, True)
        self.next_button.pack(side="right")
        self.next_button.state(["disabled"])
        columns = tk.Frame(self.page, bg=BG)
        columns.pack(fill="both", expand=True)
        side = panel(columns)
        side.pack(side="right", fill="y", padx=(10, 0))
        for index, name in enumerate(CALIBRATION_STEPS, start=1):
            step = label(side, f"{index}   {name}", fg=MUTED, bg=SURFACE, size=9)
            step.configure(padx=12, pady=9)
            step.pack(fill="x")
            self.step_rows.append(step)
        self.camera_view(panel_for(columns), "Preparing tracking models…")
        self.instruction = label(self.page, "Preparing tracking models…", bold=True, wrap=610)
        self.instruction.pack(fill="x", pady=(8, 1))
        self.hero_status = label(self.page, "This may take a moment on first run.", fg=MUTED)
        self.hero_status.pack(fill="x", pady=(0, 4))
        self.progress = ttk.Progressbar(self.page, maximum=100)
        self.progress.pack(fill="x")

    def start_sample(self) -> None:
        if self.next_button is not None:
            self.next_button.state(["disabled"])
        if self.worker is not None and self.worker.mode == "calibration":
            self.worker.sample.set()

    def show_ready(self) -> None:
        self.title("You’re ready to monitor", "Your calibration is saved. Choose your reminders.")
        actions = self.actions()
        button(actions, "Recalibrate", self.go_camera).pack(side="left")
        button(actions, "Start monitoring", self.begin, True).pack(side="right")
        self.preferences(self.page)

    def preferences(self, parent: tk.Misc) -> None:
        area = panel(parent)
        area.pack(fill="x")
        inner = tk.Frame(area, bg=SURFACE, padx=20, pady=16)
        inner.pack(fill="x")
        self.sound = tk.StringVar(value=self.config.alerts.sound.capitalize())
        self.microphone = tk.BooleanVar(value=self.config.audio.enabled)
        self.toasts = tk.BooleanVar(value=self.config.alerts.desktop_toast)
        label(inner, "Reminder sound", bold=True, bg=SURFACE).grid(row=0, column=0, sticky="w")
        ttk.Combobox(inner, textvariable=self.sound, values=("Bell", "Chime", "Off"),
                     width=12, state="readonly").grid(row=0, column=1, sticky="w", padx=16)
        ttk.Checkbutton(inner, text="Show desktop notifications", variable=self.toasts).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ttk.Checkbutton(inner, text="Pause lip reminders when microphone volume is high",
                        variable=self.microphone).grid(row=2, column=0, columnspan=2, sticky="w", pady=(9, 0))
        label(inner, "The microphone is optional. Only live volume is measured.",
              fg=MUTED, size=9, bg=SURFACE, wrap=430).grid(row=3, column=0, columnspan=2,
                                                          sticky="w", pady=(6, 1))

    def save_preferences(self) -> bool:
        updated = replace(
            self.config, audio=replace(self.config.audio, enabled=self.microphone.get()),
            alerts=replace(self.config.alerts, sound=self.sound.get().lower(),
                           desktop_toast=self.toasts.get()),
        )
        try:
            save_config(updated, self.config_path)
        except (OSError, ValueError) as error:
            self.set_status(f"Could not save settings. {error}", warning=True)
            return False
        self.config = updated
        return True

    def begin(self) -> None:
        if self.save_preferences():
            self.open("Live")
            self.schedule("monitor")

    def show_live(self) -> None:
        self.title("Live monitoring", "Check your tracking states or leave this session running in the background.")
        actions = self.actions()
        self.next_button = button(actions, "Start monitoring", self.toggle_monitor, True)
        self.next_button.pack(side="right")
        ttk.Checkbutton(actions, text="Show camera", variable=self.preview_enabled,
                        command=self.refresh_preview_options).pack(side="left")
        ttk.Checkbutton(actions, text="Landmark overlay", variable=self.debug,
                        command=self.refresh_preview_options).pack(side="left", padx=(10, 0))
        row = tk.Frame(self.page, bg=BG)
        row.pack(fill="both", expand=True)
        details = panel(row)
        details.configure(width=218)
        details.pack(side="right", fill="y", padx=(10, 0))
        details.pack_propagate(False)
        for index, (key, name) in enumerate(
            (("mouth", "Lip separation"), ("attention", "Gaze zone"), ("posture", "Posture"))
        ):
            if index:
                tk.Frame(details, bg=LINE, height=1).pack(fill="x", padx=13, pady=5)
            label(details, name, bg=SURFACE, fg=MUTED, size=9).pack(fill="x", padx=13, pady=(9, 0))
            value = label(details, "Waiting for tracking", bg=SURFACE, bold=True, wrap=180)
            value.pack(fill="x", padx=13, pady=(3, 8))
            self.metric_values[key] = value
        self.hero_status = label(details, "Session stopped", bg=SURFACE, fg=MUTED, wrap=180, size=9)
        self.hero_status.pack(fill="x", padx=13, pady=(7, 8))
        self.camera_view(panel_for(row), "Camera off")
        self.sync_live_button()

    def refresh_preview_options(self) -> None:
        if self.view is not None and not self.preview_enabled.get():
            self.view.update(message="Camera preview hidden")

    def toggle_monitor(self) -> None:
        running = bool(self.worker and self.worker.mode == "monitor" and not self.worker.closed)
        self.schedule(None if running else "monitor")

    def sync_live_button(self) -> None:
        if self.screen != "Live" or self.next_button is None:
            return
        if self.pending == "monitor":
            self.next_button.configure(text="Starting…", state="disabled")
        elif self.worker and self.worker.mode == "monitor" and not self.worker.closed:
            self.next_button.configure(text="Stop monitoring", state="normal")
        elif self.worker:
            self.next_button.configure(text="Stopping…", state="disabled")
        else:
            self.next_button.configure(text="Start monitoring", state="normal")
            if self.hero_status is not None:
                self.hero_status.configure(text="Session stopped", fg=MUTED)

    def show_settings(self) -> None:
        self.title("Settings", "Manage reminders or recalibrate after changing your camera or seating.")
        actions = self.actions()
        button(actions, "Set up camera again", self.go_camera).pack(side="left")
        button(actions, "Save settings", self.commit_settings, True).pack(side="right")
        self.preferences(self.page)
        label(self.page, "Settings changes take effect when you start the next session.",
              fg=MUTED, wrap=550).pack(fill="x", pady=(12, 0))

    def commit_settings(self) -> None:
        if self.save_preferences():
            self.set_status("Settings saved. They’ll apply to the next session.")

    def show_history(self) -> None:
        self.title("Session history", "Review daily totals or select a recorded session.")
        actions = self.actions()
        for group in ("Days", "Sessions"):
            ttk.Radiobutton(actions, text=group, value=group, variable=self.history_group,
                            command=self.refresh_history).pack(side="left", padx=(0, 12))
        button(actions, "Refresh", self.refresh_history).pack(side="right")
        self.history_detail = label(self.page, "", fg=MUTED, wrap=665)
        self.history_detail.pack(side="bottom", fill="x", pady=(10, 0))
        wrapper = panel(self.page)
        wrapper.pack(fill="both", expand=True)
        self.table = ttk.Treeview(wrapper, columns=("date", "duration", "mouth", "posture", "alerts"),
                                  show="headings", selectmode="browse", height=6)
        for key, caption, width in (
            ("date", "Local date", 172), ("duration", "Duration", 90),
            ("mouth", "Lips parted", 105), ("posture", "Upright", 86), ("alerts", "Alerts", 68),
        ):
            self.table.heading(key, text=caption)
            self.table.column(key, width=width, minwidth=60, anchor="w", stretch=key == "date")
        scrollbar = ttk.Scrollbar(wrapper, command=self.table.yview)
        scrollbar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.history_selection)
        self.refresh_history()

    def refresh_history(self) -> None:
        self.table.delete(*self.table.get_children())
        self.history_rows: dict[str, Totals] = {}
        path = self.data_dir / "sessions.db"
        try:
            days, sessions = collect_stats(path) if path.is_file() else ({}, [])
        except (OSError, sqlite3.Error) as error:
            self.history_detail.configure(text=f"Could not read history. {error}", fg=AMBER)
            return
        if self.history_group.get() == "Days":
            rows = [(day.isoformat(), total) for day, total in sorted(days.items(), reverse=True)]
        else:
            rows = [(datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S"), total)
                    for _, start, total in sorted(sessions, key=lambda item: item[1], reverse=True)]
        for name, total in rows:
            key = self.table.insert("", "end", values=(
                name, str(timedelta(seconds=int(total.duration + 0.5))),
                total.percent("mouth", "MOUTH_OPEN"), total.percent("posture", "GOOD_POSTURE"),
                sum(total.alerts.values()),
            ))
            self.history_rows[key] = total
        if rows:
            first = self.table.get_children()[0]
            self.table.selection_set(first)
            self.history_selection()
        else:
            self.history_detail.configure(text="Start a monitoring session to populate this report.",
                                          fg=MUTED)

    def history_selection(self, _event: tk.Event | None = None) -> None:
        selected = self.table.selection()
        if not selected or selected[0] not in self.history_rows:
            return
        total = self.history_rows[selected[0]]
        captions = ("Monitor", "Left", "Right", "Keyboard", "Away")
        zones = "   ".join(f"{name} {total.percent('attention', zone)}"
                           for name, zone in zip(captions, ZONES))
        self.history_detail.configure(text=f"Gaze   {zones}\nPercentages use time with a known state.",
                                      fg=MUTED)

    def set_status(self, message: str, warning: bool = False) -> None:
        self.status.configure(text=message, fg=AMBER if warning else MUTED)

    def schedule(self, mode: Mode | None) -> None:
        self.pending = mode
        self.preview_ready = False
        self.audio_warning = ""
        if self.view is not None:
            self.view.update(message="Opening camera…" if mode else "Camera off")
        if self.next_button is not None and self.screen in ("Camera", "Calibration"):
            self.next_button.state(["disabled"])
        if self.worker is not None:
            self.worker.stop.set()
        else:
            self.launch_pending()
        self.sync_live_button()

    def launch_pending(self) -> None:
        if self.pending is None or self.closing:
            return
        mode, self.pending = self.pending, None
        config = self.config
        if mode != "monitor":
            config = replace(config, camera=replace(config.camera, index=self.setup_index))
        self.worker = CameraWorker(mode, config, self.data_dir, self.model_dir)
        self.worker.thread.start()

    def poll(self) -> None:
        worker = self.worker
        if worker is not None:
            # A worker that finishes during this poll may still have a result queued.
            finished = not worker.thread.is_alive()
            while True:
                try:
                    event, value = worker.events.get_nowait()
                except Empty:
                    break
                if worker.closed:
                    continue
                if event == "calibrated" and isinstance(value, Config):
                    self.config = value
                    self.error = ""
                    self.open("Ready")
                elif event == "audio":
                    self.audio_warning = str(value)
                elif event != "done":
                    self.set_status(str(value), warning=event in ("error", "notice"))
            preview = worker.take_preview()
            if preview is not None and not worker.closed:
                self.render_preview(worker.mode, preview)
            if finished:
                self.worker = None
                self.launch_pending()
                self.sync_live_button()

        if self.closing and (self.worker is None or monotonic() >= self.close_at):
            self.root.destroy()
            return
        self.root.after(60, self.poll)

    def render_preview(self, mode: Mode, preview: Preview) -> None:
        pages = {"camera": "Camera", "calibration": "Calibration", "monitor": "Live"}
        if pages[mode] != self.screen:
            return
        frame = preview.frame
        detected = frame is not None
        if mode == "monitor":
            self.render_live(preview)
            return
        if self.view is not None:
            self.view.update(frame, "Camera unavailable. Reconnecting…")
        if mode == "camera":
            self.update_camera_status(detected)
        elif mode == "calibration":
            self.update_calibration_status(preview, detected)

    def update_camera_status(self, available: bool) -> None:
        if self.hero_status is not None:
            self.hero_status.configure(text="Camera connected" if available else "Camera unavailable",
                                       fg=ACCENT if available else AMBER)
        if self.next_button is not None:
            self.next_button.state(["!disabled"] if available else ["disabled"])

    def update_calibration_status(self, preview: Preview, available: bool) -> None:
        if preview.instruction != self.calibration_instruction:
            if self.calibration_instruction:
                self.calibration_step += 1
            self.calibration_instruction = preview.instruction
            self.set_status("Your calibration stays on this device.")
            for index, step in enumerate(self.step_rows):
                step.configure(fg=ACCENT if index <= self.calibration_step else MUTED,
                               bg=RAISED if index == self.calibration_step else SURFACE)
        self.instruction.configure(text=preview.instruction)
        feedback = preview.feedback
        self.hero_status.configure(text=feedback)
        ready = available and feedback.startswith("Ready")
        if self.next_button is not None:
            self.next_button.configure(text="Start sample" if ready or not available else "Sampling…")
            self.next_button.state(["!disabled"] if ready else ["disabled"])
        if self.progress is not None:
            duration = 3.0 if self.calibration_step < 2 else 2.0
            remaining = float(feedback.split()[2][:-1]) if feedback.startswith("Hold still") else duration
            self.progress.configure(value=100 * max(0.0, 1 - remaining / duration))

    def render_live(self, preview: Preview) -> None:
        frame, readout = preview.frame, preview.readout
        if self.view is not None:
            if self.preview_enabled.get():
                if frame is not None and self.debug.get() and readout is not None:
                    from overlay import annotate

                    frame = frame.copy()
                    annotate(frame, preview.face, preview.pose, readout.baseline)
                self.view.update(frame, "Camera unavailable. Reconnecting…")
            elif self.view.frame is not None:
                self.view.update(message="Camera preview hidden")
        if readout is None:
            return
        for key, state in readout.states.items():
            self.metric_values[key].configure(
                text=STATES[state], fg=AMBER if state in readout.active else TEXT
            )
        if self.hero_status is not None:
            text = "Monitoring" if frame is not None else "Camera reconnecting"
            self.hero_status.configure(text=text, fg=ACCENT if frame is not None else AMBER)
        if self.audio_warning:
            self.set_status(self.audio_warning, warning=True)
        elif readout.suppressed:
            self.set_status("Microphone activity detected. Lip reminders paused.")
        else:
            self.set_status("Frames and audio stay on this device.")

    def close(self) -> None:
        if self.closing:
            return
        self.closing = True
        self.close_at = monotonic() + 5
        self.schedule(None)
        self.set_status("Closing Mew Check…")


def panel_for(parent: tk.Misc) -> tk.Frame:
    frame = panel(parent, VIEW)
    frame.pack(fill="both", expand=True)
    return frame


def main(packaged_models: Path | None = None) -> None:
    root = tk.Tk()
    MewCheck(root, data_directory(packaged_models is not None), packaged_models)
    root.mainloop()


if __name__ == "__main__":
    main()
