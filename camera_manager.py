"""Camera management with automatic reconnection and frame capture."""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from config import AppConfig


class CameraManager:
    """Wraps cv2.VideoCapture with reconnection logic and status reporting."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._cap: cv2.VideoCapture | None = None
        self._is_open = False
        self._last_frame_time = 0.0
        self._reconnect_interval = 2.0  # seconds

    def open(self) -> bool:
        if self._is_open:
            return True
        self._cap = cv2.VideoCapture(self.config.camera_index)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            self._is_open = False
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._is_open = True
        self._last_frame_time = time.monotonic()
        return True

    def read(self) -> tuple[bool, any]:
        """Read a frame. Returns (ok, frame). If camera is lost, attempts reconnect."""
        if not self._is_open or self._cap is None:
            if time.monotonic() - self._last_frame_time > self._reconnect_interval:
                return self._try_reconnect_read()
            return False, None

        ok, frame = self._cap.read()
        if ok:
            self._last_frame_time = time.monotonic()
            return True, frame

        # Frame read failed — try reconnect
        self._cap.release()
        self._cap = None
        self._is_open = False
        return self._try_reconnect_read()

    def _try_reconnect_read(self) -> tuple[bool, any]:
        if self.open():
            ok, frame = self._cap.read() if self._cap else (False, None)
            if ok:
                self._last_frame_time = time.monotonic()
                return True, frame
        return False, None

    def is_open(self) -> bool:
        return self._is_open

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._is_open = False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.release()
