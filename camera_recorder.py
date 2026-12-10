from __future__ import annotations

import shutil
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None

SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = SCRIPT_DIR / "Recordings"

# Conservative defaults for Raspberry Pi 3 (1 GB RAM, slow SD card).
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 10
MIN_FREE_MB = 300
PREVIEW_MAX_WIDTH = 640
PREVIEW_INTERVAL_MS = 150  # ~6.5 Hz preview; recording uses DEFAULT_FPS independently


class CameraRecorderApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Camera Recorder")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        SAVE_DIR.mkdir(parents=True, exist_ok=True)

        self.cap: cv2.VideoCapture | None = None
        self.writer: cv2.VideoWriter | None = None
        self.out_path: Path | None = None
        self.recording = False
        self.running = True
        self.record_started_at = 0.0
        self.frames_written = 0
        self.frames_dropped = 0
        self.record_size = (DEFAULT_WIDTH, DEFAULT_HEIGHT)

        self.lock = threading.Lock()
        self.latest_bgr: np.ndarray | None = None
        self._photo = None

        self.status = tk.StringVar(value="Opening camera...")
        self.path_var = tk.StringVar(value=f"Save folder: {SAVE_DIR}")
        self.width_var = tk.StringVar(value=str(DEFAULT_WIDTH))
        self.height_var = tk.StringVar(value=str(DEFAULT_HEIGHT))
        self.fps_var = tk.StringVar(value=str(DEFAULT_FPS))

        self._build_ui()
        self._open_camera()
        threading.Thread(target=self._capture_loop, daemon=True).start()
        self.root.after(PREVIEW_INTERVAL_MS, self._update_preview)

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill=tk.X)

        self.play_btn = ttk.Button(top, text="Play", command=self.start_recording)
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.stop_btn = ttk.Button(top, text="Stop", command=self.stop_recording, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(top, text="W").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.width_var, width=5).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(top, text="H").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.height_var, width=5).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(top, text="FPS").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.fps_var, width=4).pack(side=tk.LEFT, padx=(2, 0))

        ttk.Label(self.root, textvariable=self.status, padding=(8, 4)).pack(fill=tk.X)
        ttk.Label(self.root, textvariable=self.path_var, padding=(8, 0)).pack(fill=tk.X)

        self.preview = ttk.Label(self.root)
        self.preview.pack(padx=8, pady=8)

        hint = (
            "Play starts recording. Stop saves the file and closes it.\n"
            "Frames are written to disk as they arrive (nothing is kept in RAM).\n"
            "If the Pi falls behind, frames are dropped instead of queued."
        )
        ttk.Label(self.root, text=hint, padding=(8, 0, 8, 8)).pack(fill=tk.X)

    def _open_camera(self) -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.status.set("Could not open camera (index 0)")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DEFAULT_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, DEFAULT_FPS)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.cap = cap
        self.status.set("Camera ready — press Play to record")

    def _capture_loop(self) -> None:
        last_write_time = 0.0
        while self.running:
            cap = self.cap
            if cap is None or not cap.isOpened():
                time.sleep(0.05)
                continue
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue

            with self.lock:
                self.latest_bgr = frame.copy()
                writer = self.writer
                recording = self.recording
                fps = self._current_fps()
                rec_w, rec_h = self.record_size

            if recording and writer is not None:
                now = time.monotonic()
                min_interval = 1.0 / max(fps, 1)
                # Drop the frame if encoding/SD write is still busy from the previous one.
                if now - last_write_time >= min_interval:
                    if frame.shape[1] != rec_w or frame.shape[0] != rec_h:
                        frame = cv2.resize(frame, (rec_w, rec_h), interpolation=cv2.INTER_AREA)
                    writer.write(frame)
                    last_write_time = now
                    with self.lock:
                        self.frames_written += 1
                else:
                    with self.lock:
                        self.frames_dropped += 1
            else:
                time.sleep(0.01)

    def _current_fps(self) -> float:
        try:
            return max(1.0, float(self.fps_var.get()))
        except ValueError:
            return float(DEFAULT_FPS)

    def _free_mb(self) -> float:
        usage = shutil.disk_usage(SAVE_DIR)
        return usage.free / (1024 * 1024)

    def start_recording(self) -> None:
        if self.recording:
            return
        if self.cap is None or not self.cap.isOpened():
            messagebox.showerror("Camera", "Camera is not open.")
            return
        if Image is None:
            messagebox.showerror("Missing package", "Pillow is required for the preview.")
            return
        if self._free_mb() < MIN_FREE_MB:
            messagebox.showerror(
                "Disk",
                f"Less than {MIN_FREE_MB} MB free on the disk.\n"
                f"Delete old files in:\n{SAVE_DIR}",
            )
            return
        try:
            width = int(self.width_var.get())
            height = int(self.height_var.get())
            fps = float(self.fps_var.get())
        except ValueError:
            messagebox.showerror("Settings", "Width, height and FPS must be numbers.")
            return
        if width < 160 or height < 120 or fps < 1 or fps > 30:
            messagebox.showerror("Settings", "Use e.g. 640x480 at 10 FPS (max 30).")
            return

        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_path = SAVE_DIR / f"rec_{stamp}.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            messagebox.showerror("Recorder", "Could not create video file.")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        with self.lock:
            self.writer = writer
            self.out_path = out_path
            self.recording = True
            self.record_started_at = time.monotonic()
            self.frames_written = 0
            self.frames_dropped = 0
            self.record_size = (width, height)

        self.play_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.path_var.set(f"Recording to: {out_path}")
        self.status.set("Recording...")

    def stop_recording(self) -> None:
        writer = None
        out_path = None
        written = 0
        dropped = 0
        elapsed = 0.0
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            writer = self.writer
            self.writer = None
            out_path = self.out_path
            written = self.frames_written
            dropped = self.frames_dropped
            elapsed = time.monotonic() - self.record_started_at
        if writer is not None:
            writer.release()

        self.play_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        size_mb = out_path.stat().st_size / (1024 * 1024) if out_path and out_path.exists() else 0
        self.path_var.set(f"Saved: {out_path}")
        self.status.set(
            f"Saved {elapsed:.1f}s | {written} frames written, {dropped} dropped | {size_mb:.1f} MB"
        )

    def _update_preview(self) -> None:
        if not self.running:
            return
        with self.lock:
            frame = None if self.latest_bgr is None else self.latest_bgr.copy()
            recording = self.recording
            started = self.record_started_at
            written = self.frames_written
            dropped = self.frames_dropped
        if frame is not None and Image is not None:
            h, w = frame.shape[:2]
            if w > PREVIEW_MAX_WIDTH:
                scale = PREVIEW_MAX_WIDTH / w
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._photo = ImageTk.PhotoImage(img)
            self.preview.configure(image=self._photo)
        if recording:
            elapsed = time.monotonic() - started
            free = self._free_mb()
            self.status.set(
                f"Recording {elapsed:6.1f}s | written {written} | dropped {dropped} | "
                f"free {free:.0f} MB"
            )
            if free < MIN_FREE_MB:
                self.stop_recording()
                messagebox.showwarning(
                    "Disk full",
                    f"Stopped automatically: less than {MIN_FREE_MB} MB free.\nFile was saved.",
                )
        self.root.after(PREVIEW_INTERVAL_MS, self._update_preview)

    def _on_close(self) -> None:
        if self.recording:
            self.stop_recording()
        self.running = False
        time.sleep(0.05)
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    if Image is None:
        raise SystemExit("Install Pillow: pip install Pillow")
    CameraRecorderApp().run()
