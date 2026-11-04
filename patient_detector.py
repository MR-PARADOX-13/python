"""Human detection using OpenCV HOG + SVM (no model download required).

Provides person bounding boxes and confidence scores. Anonymous tracking IDs
are assigned by the tracker; no facial recognition or identity inference.
"""

from __future__ import annotations

import cv2
import numpy as np

from config import AppConfig


class HumanDetector:
    """OpenCV HOG-based person detector."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._scale = 1.0  # downscale factor for speed

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Detect people in a frame.

        Returns list of dicts: {bbox: (x, y, w, h), confidence: float, center: (cx, cy)}
        """
        if frame is None:
            return []

        # Resize for faster detection while keeping aspect ratio
        h, w = frame.shape[:2]
        max_dim = 640
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            small = cv2.resize(frame, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        boxes, weights = self._hog.detectMultiScale(
            gray,
            winStride=(8, 8),
            padding=(16, 16),
            scale=1.05,
        )

        detections: list[dict] = []
        for (x, y, w, h), weight in zip(boxes, weights):
            # Scale back to original resolution
            x1 = int(x / scale)
            y1 = int(y / scale)
            w2 = int(w / scale)
            h2 = int(h / scale)
            cx = x1 + w2 // 2
            cy = y1 + h2 // 2
            conf = float(weight)
            detections.append({
                "bbox": (x1, y1, w2, h2),
                "confidence": conf,
                "center": (cx, cy),
            })

        return detections

    def draw(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        """Draw detection boxes and confidence on frame (in-place)."""
        for det in detections:
            x, y, w, h = det["bbox"]
            conf = det["confidence"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"person {conf:.2f}",
                (x, max(15, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        return frame
