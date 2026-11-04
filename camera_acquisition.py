"""Threaded camera acquisition with configurable resolution, frame rate,
timestamps, frame-drop detection, and reconnection.

Runs capture on a background thread so the UI thread never blocks on
``cv2.VideoCapture.read()``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2

from config import AppConfig


@dataclass
class Frame:
    """A single captured frame with metadata."""
    image: "cv2.Mat"  # type: ignore[name-defined]
    timestamp: float  # monotonic seconds
    frame_index: int
    dropped: bool = False


@dataclass
class CameraStats:
    """Runtime camera statistics."""
    frames_captured: int = 0
    frames_dropped: int = 0
    reconnects: int = 0
    last_frame_time: Optional[float] = None
    average_fps: float = 0.0
    is_open: bool = False
    resolution: tuple[int, int] = (0, 0)
    fps: float = 0.0


class CameraAcquisition:
    """Threaded camera capture.

    Parameters
    ----------
    config:
        Application configuration (camera_index, resolution, fps).
    max_buffer:
        Maximum number of frames to keep in the internal buffer.
    """

    def __init__(self, config: AppConfig, max_buffer: int = 120):
        self.config = config
        self.max_buffer = max_buffer
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest: Optional[Frame] = None
        self._buffer: deque[Frame] = deque(maxlen=max_buffer)
        self._stats = CameraStats()
        self._width = int(getattr(config, "camera_width", 1280))
        self._height = int(getattr(config, "camera_height", 720))
        self._fps = float(getattr(config, "camera_fps", 30))

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def open(self) -> bool:
        """Open the camera and start the capture thread."""
        self.close()
        self._cap = cv2.VideoCapture(self.config.camera_index)
        if not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
            self._cap = None
            self._stats.is_open = False
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        # Read back actual settings
        self._stats.resolution = (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._stats.fps = self._cap.get(cv2.CAP_PROP_FPS) or self._fps

        self._stop.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._stats.is_open = True
        return True

    def close(self) -> None:
        """Stop the capture thread and release the camera."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._frame_lock:
            self._latest = None
            self._buffer.clear()
        self._stats.is_open = False

    def is_open(self) -> bool:
        return self._stats.is_open and self._cap is not None

    def read(self) -> tuple[bool, Optional["cv2.Mat"], Optional[float]]:
        """Return the latest frame.

        Returns
        -------
        (ok, image, timestamp_ms)
            ``image`` is a BGR numpy array, ``timestamp_ms`` is seconds since
            epoch (monotonic). Returns ``(False, None, None)`` if no frame
            is available yet.
        """
        with self._frame_lock:
            if self._latest is None:
                return False, None, None
            frame = self._latest
        return True, frame.image, frame.timestamp

    def stats(self) -> CameraStats:
        """Return a snapshot of camera statistics."""
        return self._stats

    # ------------------------------------------------------------------ #
    # Internal capture loop
    # ------------------------------------------------------------------ #
    def _capture_loop(self) -> None:
        frame_index = 0
        last_time = time.monotonic()
        fps_times: deque[float] = deque(maxlen=30)

        while not self._stop.is_set():
            if self._cap is None:
                break

            ok, frame = self._cap.read()
            now = time.monotonic()

            if not ok:
                # Frame read failed — count as dropped, attempt reconnect
                self._stats.frames_dropped += 1
                self._attempt_reconnect()
                time.sleep(0.01)
                continue

            frame_index += 1
            self._stats.frames_captured += 1
            self._stats.last_frame_time = now

            # FPS estimation
            fps_times.append(now - last_time)
            last_time = now
            if len(fps_times) > 1:
                avg_dt = sum(fps_times) / len(fps_times)
                self._stats.average_fps = 1.0 / avg_dt if avg_dt > 0 else 0.0

            captured = Frame(
                image=frame,
                timestamp=now,
                frame_index=frame_index,
            )

            with self._frame_lock:
                self._latest = captured
                self._buffer.append(captured)

            # Throttle to requested FPS
            target_dt = 1.0 / self._fps if self._fps > 0 else 0
            elapsed = time.monotonic() - now
            sleep_dt = target_dt - elapsed
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    def _attempt_reconnect(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.config.camera_index)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self._cap.set(cv2.CAP_PROP_FPS, self._fps)
            self._stats.reconnects += 1
        else:
            if self._cap is not None:
                self._cap.release()
            self._cap = None
            self._stats.is_open = False

    def __enter__(self) -> "CameraAcquisition":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()
